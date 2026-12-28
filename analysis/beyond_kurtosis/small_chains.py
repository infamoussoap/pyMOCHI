"""Short new chains at N = 32, 48 or 64 (2 x 3,000 moves a field), with the pattern saved.   python3 small_chains.py N
Needs the sampler program: set ZEITLIN_DUMP, or build fast/zeitlin_fast_dump.cpp as in the step 6 notes.  Finished chains are skipped."""
import sys,os,argparse
H=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,os.path.join(H,'..','..','python'))
H = os.path.join(H, '..', '..', 'results', 'beyond_kurtosis')
import step6_sampler as S
from start_fields import blob_field
from concurrent.futures import ProcessPoolExecutor
S.N=int(sys.argv[1]); S.original=lambda a,s: blob_field(S.model(),3000+s); a=argparse.Namespace(out=os.path.join(H,'small_chains'))
def one(j): return S.base(a,j)[-28:]+' '+S.chain(a,j,3000)
if __name__=='__main__':
    os.makedirs(a.out, exist_ok=True)

    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one,[(s,p,0,3000) for s in range(1,17) for p in S.PATTERNS]): print(r,flush=True)
    print('DONE',S.N)
