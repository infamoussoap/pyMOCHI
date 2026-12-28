"""Follow-up on field 13: does the matrix theory, started from the sampled pattern, reach the same flow?   python3 from_mean.py 96 13   (needs python-flint)"""
import os,sys,numpy as np,time,json; H=os.path.dirname(os.path.abspath(__file__)); N,s=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x']
sys.path.insert(0,os.path.join(H,'..','..','python')); import step6_theory as T
H = os.path.join(H, '..', '..', 'results', 'beyond_kurtosis')
r=np.load(os.path.join(H,f'res/{N}_{s}.npz')); K=288; d=T.DEG[:K]; w=np.zeros(440); w[:K]=r['mean']/np.exp(-d*(d+1)/64); w[d.shape[0]:]=0; w[:K][d>10]=0
z,lam,E=T.problem(N,s); print('lam ends',np.round(lam[:6],2),np.round(lam[-6:],2),flush=True); m=T.Matrix(z,lam); w*=np.sqrt(E/T.energy(w)); f=lambda w:(lambda q:(round(float(q.min()),3),round(float(q.max()),3)))(T.FY@(w*np.exp(-T.LAM/64)))
print('start ends',f(w)); t=time.time()
for k in range(6):
    h,b,w=T.climb(m,w,E,1); G=m(h,False)[0]; print(k,'S',round((G-h@w)*N*N,3),f(w),round(time.time()-t),'s',flush=True)
q=T.finish(m,h,b,E)
if q: h,b,G,w,C=q; e,v=T.curvature(b,w,C); print('END S',round((G-h@w)*N*N,4),f(w),'rising',(e>1e-6*abs(e[-1])).sum(),'softest',np.sort(abs(e))[3:6],T.layout(w)['kurt_mean'])
o=[q for q in json.load(open(os.path.join(H,'theory_flows.json')))['flows'] if (q['N'],q['field'],q['theory'])==(N,s,'matrix')][0]
w=np.array(o['w']); print('saved flow',f(w),'kurtosis',o['kurtosis_deg20'])
