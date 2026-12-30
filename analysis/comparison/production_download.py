"""Export a completed production run and audit every checkpoint."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
import experiment as driver


def download(location, root, workers):
    store = driver.open_store(location)
    plan = driver.read_plan(store, check_source=True)
    records = driver.snapshot(store, plan)
    total = driver.total_moves(plan)

    if set(records) != set(plan['chains']) or any(
            info['offset'] != total for _, info in records.values()):
        raise ValueError('Production run is incomplete')

    root.mkdir(exist_ok=True, parents=True)
    manifest = root / 'plan.json'

    if manifest.exists():
        if json.loads(manifest.read_text()) != plan:
            raise ValueError('Mismatched plan')
    elif any(root.iterdir()):
        raise ValueError('Expected an empty directory for a new export')
    else:
        manifest.write_text(json.dumps(plan, indent=2))

    def export(job):
        name = driver.job_name(job)
        version, info = records[name]
        path = root / (name + '.npz')

        if not path.exists():
            data = driver.checked_data(store, name, version, info)
            driver.validate(driver.decode(data), job, plan, total)

            with tempfile.NamedTemporaryFile(dir=root) as temp:
                temp.write(data)
                temp.flush()
                os.link(temp.name, path)

        data = path.read_bytes()

        if driver.checksum(data) != info['sha256']:
            raise ValueError(f'Local checksum mismatch for {name}')

        driver.validate(driver.decode(data), job, plan, total)
        return f"{info['sha256']}  {path.name}\n"

    checks = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(export, driver.jobs(plan['profile'])):
            checks.append(line)

            if len(checks) % 32 == 0:
                print(len(checks), 'verified', flush=True)

    if len(checks) != len(list(root.glob('*.npz'))):
        raise ValueError('Unexpected local checkpoints')

    (root / 'SHA256SUMS').write_text(''.join(checks))
    print('All checkpoint checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('location')
    parser.add_argument('root', type=Path)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    download(args.location, args.root, args.workers)
