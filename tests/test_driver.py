"""Local tests for the shared HMC driver. No cloud credentials required."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import experiment as driver
import experiment_chain as chain
from experiment_store import Conflict, Local, storage_client
import numpy as np


def reference(folder, job, record, config):
    """Run ordinary HMC once without any checkpoint options."""
    start = folder / 'start.bin'
    record['start'].tofile(start)
    cmd = [chain.BINARY, '--N', job.n, '--init', start, '--accelerated',
           '--out', folder / 'once', '--seed', record['seed'],
           '--eps', config['initial_scale'] / job.n, '--E', record['energy'],
           '--burn', config['adapt'], '--target', config['target'],
           '--steps', config['steps'], '--cdump', config['stride'],
           '--traj', config['settle'] + config['retain']]
    subprocess.run(list(map(str, cmd)), check=True, capture_output=True)
    rows = np.genfromtxt(folder / 'once.csv', names=True, delimiter=',')
    W = np.fromfile(folder / 'once_final.bin', complex)
    D = np.fromfile(folder / 'once_dump.bin', np.complex64)
    D = D.reshape(-1, job.n, job.n)[config['settle'] // config['stride']:]

    with chain.resolution(job.n):
        coef = chain.sampler.large_scale(chain.model(job.n), D)

    np.testing.assert_array_equal(record['final'], W.reshape(job.n, job.n))
    np.testing.assert_allclose(record['coef'], coef, atol=1e-7)

    for column in chain.COLUMNS:
        expected = rows[column][config['settle']:]
        np.testing.assert_array_equal(record[column], expected)


class CredentialTests(unittest.TestCase):
    def test_account_selection(self):
        try:
            from google.cloud import storage
        except ImportError:
            self.skipTest('optional google-cloud-storage package missing')

        with patch.dict(os.environ, {}, clear=True):
            with patch.object(storage, 'Client') as client:
                storage_client()
                client.assert_called_once_with()
                os.environ['GOOGLE_CLOUD_PROJECT'] = 'example-project'
                os.environ['ZEITLIN_GCLOUD_ACCOUNT'] = 'user@example.org'
                storage_client()
                args = client.call_args.kwargs

        self.assertEqual(args['project'], 'example-project')
        credentials = args['credentials']
        cmd = ['gcloud', 'auth', 'print-access-token', '--quiet',
               '--account=user@example.org']

        with patch('subprocess.check_output') as output:
            output.side_effect = ['one\n', 'two\n', '']

            for value in ['one', 'two']:
                credentials.refresh(None)
                self.assertEqual(credentials.token, value)
                output.assert_called_with(cmd, text=True, timeout=60)

            with self.assertRaises(RuntimeError):
                credentials.refresh(None)


class DriverTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.store = Local(self.path)
        self.config = chain.plan('smoke', 5678)
        self.job = next(chain.jobs('smoke'))

    def test_grid(self):
        config = chain.plan('paper', 2**32 - 1)
        jobs = list(chain.jobs('paper'))
        seeds = [s for job in jobs for s in chain.seeds(job, config)]
        self.assertEqual(len(set(config['chains'])), 1408)
        self.assertEqual(len(set(seeds)), 2816)
        self.assertLess(max(seeds), 2**53)
        self.assertEqual(chain.total_moves(config), 15000)

        for n in chain.SIZES:
            job = next(j for j in jobs if j.n == n)
            offsets = [0]

            while offsets[-1] != 15000:
                offsets.append(chain.next_offset(job, config, offsets[-1]))

            self.assertTrue({4000, 5000}.issubset(offsets))

    def test_resolution_filter(self):
        config = chain.plan('paper', 5678)
        now = time.time()
        records = {config['chains'][0]: (1, dict(offset=200, expires=0))}
        choices, complete = driver.available(config, records, now, 32)
        self.assertFalse(complete)
        self.assertEqual(len(choices), 256)
        self.assertEqual({job.n for job, _, _ in choices}, {32})

        for job, _, _ in choices:
            records[chain.job_name(job)] = (1, dict(offset=15000))

        self.assertEqual(driver.available(config, records, now, 32),
                         ([], True))
        unfiltered, complete = driver.available(config, records, now)
        self.assertFalse(complete)
        self.assertEqual(unfiltered[0][0].n, 256)

        name = chain.job_name(choices[0][0])
        records[name] = (1, dict(offset=4000, expires=now + 10))
        self.assertEqual(driver.available(config, records, now, 32),
                         ([], False))

    def test_manifest_and_takeover(self):
        with redirect_stdout(StringIO()):
            driver.initialize(self.store, self.config)
            driver.initialize(self.store, self.config)

            with self.assertRaises(ValueError):
                driver.initialize(self.store, chain.plan('paper', 5678))

        name = chain.job_name(self.job)
        first = driver.publish(self.store, name, 0, 'mac', 10, b'first')

        with self.assertRaises(Conflict):
            driver.publish(self.store, name, 0, 'other', 0, b'')

        records = self.store.list_jobs()
        now = time.time()
        current, _ = driver.available(self.config, records, now)
        self.assertNotIn(self.job, [j for j, _, _ in current])
        later = now + driver.LEASE + 1
        choices, _ = driver.available(self.config, records, later)
        self.assertEqual(choices[0][0], self.job)
        second = driver.publish(self.store, name, first, 'vm', 10, b'first')

        with self.assertRaises(Conflict):
            driver.publish(self.store, name, first, 'mac', 20, b'stale')

        self.assertEqual(self.store.read('jobs/' + name, second), b'first')

    def test_interrupt_and_migration(self):
        launch = chain.launch

        def pause_immediately(args, allowed, pause):
            pause.touch()
            return launch(args, allowed, pause)

        def advance(record):
            out = chain.advance(self.job, self.config, record, lambda: True)
            return chain.decode(chain.encode(out))

        with patch.object(chain, 'launch', pause_immediately):
            record = advance(None)

        self.assertEqual(record['offset'], 1)
        # Force the portable engine replay used on a different C++ library.
        header, _ = record['state'].split('\n', 1)
        fields = header.split()
        fields[6] = '0'
        record['state'] = ' '.join(fields) + '\n'

        while record['offset'] < 30:
            record = advance(record)

        with patch.object(chain, 'launch', pause_immediately):
            record = advance(record)

        self.assertEqual(record['offset'], 31)
        self.assertEqual(len(record['coef']), 0)

        while record['offset'] < 60:
            record = advance(record)

        reference(self.path, self.job, record, self.config)

    def test_handoff_and_export(self):
        stop = threading.Event()
        store, config = self.store, self.config
        name = chain.job_name(self.job)
        output = self.path / 'export'

        def one_chunk(*args):
            record = chain.advance(*args)
            stop.set()
            return record

        with redirect_stdout(StringIO()):
            driver.initialize(store, config)

            with patch.object(driver, 'advance', one_chunk):
                driver.run_chain(store, config, (self.job, 0, {}),
                                 lambda: not stop.is_set())

            _, info = store.list_jobs()[name]
            self.assertEqual(info['offset'], 10)
            self.assertEqual(info['expires'], 0)
            driver.collect(store, config, output)
            self.assertFalse(list(output.glob('*.npz')))
            driver.work(Local(self.path), config, 2, threading.Event())
            completed = store.list_jobs()
            driver.work(store, config, 2, threading.Event())
            self.assertEqual(store.list_jobs(), completed)
            driver.collect(store, config, output)
            driver.collect(store, config, output)

        for job in chain.jobs('smoke'):
            path = output / (chain.job_name(job) + '.npz')
            record = chain.decode(path.read_bytes())

            with tempfile.TemporaryDirectory() as folder:
                reference(Path(folder), job, record, config)

        path.write_bytes(b'wrong')

        with self.assertRaises(ValueError):
            driver.collect(store, config, output)


if __name__ == '__main__':
    unittest.main()
