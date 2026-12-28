"""Longer fluid runs at N = 64 from equilibrium samples, to time how long the kurtosis remembers its value.

32 fields, each started from the end of its second sampler chain (eq1).  Runs go in chunks of 20,000 time units, and a chunk
starts for every field before any field gets the next, so all fields have the same length.  No new round starts once --hours
have passed (the first round always runs).  Finished chunks are skipped, so the same command resumes.
A failed run does not stop the others.  DONE is written at the end in every case and lists failed and skipped chunks.

  python3 experiments/bands/eq_long.py --wait-for PID --workers 6 --hours 2.5
"""
import argparse, os, platform, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument('--wait-for', type=int); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--hours', type=float, default=2.5)
ap.add_argument('--rounds', type=int, default=6); ap.add_argument('--chunk', type=float, default=20000); ap.add_argument('--fields', type=int, default=32)
ap.add_argument('--start', default=os.path.join(ROOT, 'results', 'step2_gcp')); ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'eq_long'))
a = ap.parse_args()
EXE = os.environ.get('ZEITLIN_BAND', os.path.join(HERE, 'zeitlin_fast_blas.' + platform.system()))
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
say = lambda *x: print(time.strftime('%H:%M:%S', time.gmtime()), *x, flush=True)
starts = [os.path.join(a.start, f'N64_seed{s}_eq1_final.bin') for s in range(1, a.fields + 1)]
missing = [f for f in starts if not os.path.exists(f)]
assert not missing and os.path.exists(EXE), (missing[:3], EXE)
os.makedirs(a.out, exist_ok=True)

def alive(pid):
    r = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
    return 'band_test.py' in r.stdout
if a.wait_for:
    say('waiting for process', a.wait_for)
    while alive(a.wait_for): time.sleep(20)

failed, skipped = [], []
def job(s, k):
    """Seconds used, 0 if the chunk was finished before, -1 if it failed or its start is missing."""
    base = os.path.join(a.out, f'N64_seed{s}_part'); o = f'{base}{k}'
    if os.path.exists(o + '_final.bin'): return s, 0.0      # written last, so it marks a finished chunk
    init = starts[s - 1] if k == 1 else f'{base}{k-1}_final.bin'
    if not os.path.exists(init):
        skipped.append((s, k)); say(f'SKIPPED field {s} chunk {k}: no {os.path.basename(init)}'); return s, -1.0
    t = time.time()
    try:
        r = subprocess.run([EXE, '--N', '64', '--init', init, '--flow', str(a.chunk), '--dt', '0.025', '--record', '5', '--out', o], env=env, capture_output=True, text=True)
        err = f'exit code {r.returncode}: {r.stderr.strip()}' if r.returncode else '' if os.path.exists(o + '_final.bin') else 'no final file written'
    except Exception as e:
        err = repr(e)
    if err:
        failed.append((s, k)); say(f'FAILED field {s} chunk {k}: {err}'); return s, -1.0
    return s, time.time() - t

DONE, MARK = os.path.join(a.out, 'DONE'), 'written by eq_long.py'
if os.path.exists(DONE) and MARK in open(DONE).read(): os.remove(DONE)      # only one that this script wrote earlier
end = 'stopped early by an error'
try:
    t0 = time.time(); say('start', EXE)
    for k in range(1, a.rounds + 1):
        if k > 1 and time.time() - t0 > a.hours * 3600 - last / 2: say('time is up before round', k); break
        r0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            for i, f in enumerate(as_completed([ex.submit(job, s, k) for s in range(1, a.fields + 1)]), 1):
                s, sec = f.result(); say(f'round {k} field {s} ({i}/{a.fields}) {sec:.0f} s')
        last = time.time() - r0; say(f'round {k} finished in {last/60:.0f} min')
    end = 'finished'
finally:
    text = time.strftime('%Y-%m-%d %H:%M:%S UTC ', time.gmtime()) + f'{MARK}, {end}\n'
    for name, L in (('failed', failed), ('skipped', skipped)):
        if L: text += name + ': ' + ', '.join(f'field {s} chunk {k}' for s, k in sorted(L)) + '\n'
    with open(DONE, 'w') as f: f.write(text)
say('ALL DONE', f'{len(failed)} failed, {len(skipped)} skipped')
