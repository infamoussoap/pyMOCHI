"""Climb from a saddle (or a rough start) to a maximum of the entropy: Newton's method with the rising directions reversed, on the surface of fixed energy
and zero angular momentum.  Each round needs one evaluation of the model.  Then step6_theory.finish and the usual test for a maximum."""
import sys,json,math,time,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, step6_theory as T
K=len(T.LM); L1=T.DEG==1
def ascend(m,h,E,save=None,n=40,size=.08,log=print):
    G,w,C=m(h); best=None
    for it in range(n):
        A=np.zeros((K,4)); A[:3,:3]=np.eye(3); A[:,3]=w/T.LAM
        q=np.linalg.qr(A,mode='complete')[0]; n_,t_=q[:,:4],q[:,4:]
        mu=np.linalg.lstsq(A,h,rcond=None)[0]; b=mu[3]
        g=-t_.T@h                                      # gradient of S along the surface
        P=np.linalg.inv(C); M=t_.T@(-P+b*np.diag(1/T.LAM))@t_
        sc=np.sqrt(np.maximum(np.diag(t_.T@P@t_),1e-300)); e,v=np.linalg.eigh(M/sc[:,None]/sc)
        step=t_@((v@((v.T@(g/sc))/np.maximum(abs(e),1e-3)))/sc)
        c=np.r_[-w[L1],E-T.energy(w)]; corr=A@np.linalg.solve(A.T@A,c)
        dw=step*min(1,size*np.linalg.norm(w)/max(np.linalg.norm(step),1e-300))+corr
        dh=P@dw; f=min(1,2./max(np.abs(dh).max(),1e-300)); r=np.linalg.norm(step)/np.linalg.norm(w); S=G-h@w
        log('   round %d S %.4f step %.1e constraint %.1e rising %d kurt %.4f'%(it,S*m.N**2 if hasattr(m,'N') else S,r,np.abs(c).max(),(e>1e-6).sum(),T.layout(w)['kurt_mean']),flush=True)
        if save: np.savez(save,h=h,b=b)
        if r<3e-3 and np.abs(c).max()<1e-5: break
        while True:
            try: G,w,C=m(h+f*dh); break
            except T.TooFar: f/=2
        h=h+f*dh
    return h,b
def maximum(kind,N,s,h,b,out,bits=None):
    ck=out+'.ck.npz'; z,lam,E=T.problem(N,s); m=T.MODELS[kind](z,lam); t=time.time()
    if bits: m.bits=bits
    def pr(*a,**k): print(s,N,*a,'| %.0f s'%(time.time()-t),flush=True)
    if os.path.exists(ck): d=np.load(ck); h,b=d['h'],float(d['b']); pr('resumed')
    for c in range(8):
        h,b=ascend(m,h,E,ck,log=pr); q=T.finish(m,h,b,E)
        if q is None: pr('finish failed'); continue
        h,b,G,w,C=q; e,v=T.curvature(b,w,C); up=int((e>1e-6*abs(e[-1])).sum()); S=float((G-h@w)*N*N); pr('STATE kurt %.4f rising %d S %.3f'%(T.layout(w)['kurt_mean'],up,S))
        if not up: break
        d=v[:,0]; y=w+.03*1.5**c*np.linalg.norm(w)*d; h=h+np.linalg.inv(C)@(y-w)*1.0
    r=dict(kind=kind,field=s,N=N,kurt=T.layout(w)['kurt_mean'],rising=up,S=S,odds=S+float(T.fluctuation(b,w,C)),b=float(b),w=w.tolist())
    json.dump(r,open(out,'w')); pr('DONE kurt %.4f rising %d odds %.3f'%(r['kurt'],up,r['odds'])); return r
if __name__=='__main__':
    s,N,src=int(sys.argv[1]),int(sys.argv[2]),json.load(open(sys.argv[3])); n0=sys.argv[4]; d=src['sizes'][n0] if 'sizes' in src else src
    w=np.array(d['w']); h=d['b']*w/T.LAM
    maximum('matrix',N,s,h,d['b'],sys.argv[5],int(sys.argv[6]))
