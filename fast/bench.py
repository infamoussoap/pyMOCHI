"""Throughput of the flow with P copies at once: total time steps per second, for several programs run in turn.

    python3 bench.py --procs 1,4,8 --sizes 32,64,96 name=program [name=program ...]
Every round runs all programs one after another, so slow drifts of the machine's load hit them alike.  The first is the reference.
"""
import argparse, os, statistics, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DT = {32: 1 / 20, 48: 1 / 30, 64: 1 / 40, 96: 1 / 60}
STEPS = {32: 6000, 48: 3000, 64: 1500, 96: 500}
p = argparse.ArgumentParser()
p.add_argument('programs', nargs='+'); p.add_argument('--procs', default='1'); p.add_argument('--sizes', default='32,64,96'); p.add_argument('--rounds', type=int, default=3)
a = p.parse_args()
progs = [x.split('=', 1) for x in a.programs]
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')


def one(exe, N, out):
    r = subprocess.run([exe, '--N', str(N), '--init', '%s/start/A%d_1.bin' % (HERE, N), '--flow', repr(STEPS[N] * DT[N]), '--dt', repr(DT[N]), '--out', out], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


with tempfile.TemporaryDirectory() as tmp:
    for N in map(int, a.sizes.split(',')):
        for P in map(int, a.procs.split(',')):
            v = {n: [] for n, _ in progs}
            for _ in range(a.rounds):
                for name, exe in progs:
                    t = time.perf_counter()
                    with ThreadPoolExecutor(P) as ex:
                        list(ex.map(lambda i: one(exe, N, '%s/o%d' % (tmp, i)), range(P)))
                    v[name].append(P * STEPS[N] / (time.perf_counter() - t))
            ref = v[progs[0][0]]
            print('N=%d procs=%d | ' % (N, P) + ' | '.join('%s %.0f steps/s, x%.2f (%.2f-%.2f)' % (n, statistics.median(x), statistics.median(q / r for q, r in zip(x, ref)), min(q / r for q, r in zip(x, ref)), max(q / r for q, r in zip(x, ref))) for n, x in v.items()), flush=True)
