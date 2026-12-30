"""Field 2 at N = 256: align the two kurtosis classes separately, score both
matrix predictions and MRS, and draw figures/field2_states.pdf (Section 9.4,
Appendix D.4). Uses only the standardized chains. Also defines the independent
alignment used to check the archived whole-flow errors."""
import sys, json, glob
from pathlib import Path
import numpy as np
R=str(Path(__file__).resolve().parents[2])+'/'
sys.path[:0]=[R+'analysis/comparison',R+'python']
import plot_maps as pm
from scipy.spatial.transform import Rotation as Ro
F=pm.FILTER; D=pm.DEG
I=np.eye(288); e=1e-5
def rot(c,rv): return pm._rotate(c, Ro.from_rotvec(rv).as_matrix())
J=[]
for a in range(3):
    v=np.zeros((288,3)); v[:,a]=e
    J.append((rot(I,v)-rot(I,-v))/(2*e))   # row action c-> c+theta*c@J
J=np.array(J)
def frames(c):
    t=(c[:,3:8]@pm.TENSOR).reshape(-1,3,3); w,v=np.linalg.eigh(t)
    v[:,:,2]*=np.sign(np.linalg.det(v))[:,None]; return v
S=[np.diag(s) for s in ([1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1])]
par=(-1.)**D
def align(c,ref):
    """best O(3) match of each row to ref (starts: 4 principal frames x parity)"""
    fr=frames(ref[None])[0]; best=None; sc=np.full(len(c),-np.inf)
    for p in (np.ones(288),par):
        b=c*p; f=frames(b)
        for s in S:
            x=pm._rotate(b, f@s@fr.T)
            for _ in range(25):
                a=np.stack([x@j for j in J],1); g=a@ref
                H=np.einsum('nai,bi->nab',a,np.array([ref@j.T for j in J])); H=(H+H.transpose(0,2,1))/2
                w,v=np.linalg.eigh(H); st=np.einsum('nij,nj,nkj,nk->ni',v,1/np.maximum(abs(w),1e-3*abs(w).max(1,keepdims=True)),v,g)
                nn=np.linalg.norm(st,axis=1,keepdims=True); st*=np.minimum(1,.15/np.maximum(nn,1e-300))
                y=rot(x,st); ok=(y@ref)>(x@ref)-1e-14; x[ok]=y[ok]
                if nn.max()<1e-8: break
            v_=x@ref; m=v_>sc
            if best is None: best=x.copy()
            best[m]=x[m]; sc[m]=v_[m]
    return best
def register(c,start=None,n=30):
    ref=c[len(c)//2] if start is None else start
    for i in range(n):
        m=align(c,ref).mean(0); ch=np.linalg.norm(m-ref)/np.linalg.norm(m); ref=m
        if ch<2e-5: break
    return align(c,ref).mean(0),i+1,ch
def err(w,mean):
    t=align(w[None],mean)[0]; return np.linalg.norm(t-mean)/np.linalg.norm(mean),t
def chains(n,f): return sorted(glob.glob(R+f'results/zeitlin-paper-20261228-cpwely/B_N{n}_seed{f}_*.npz'))

d=json.load(open(R+'results/step13/flows_n256.json'))['flows']
W={(r['field'],r['theory']):np.array(r['w'])[:288]*F for r in d}
# validate alignment against archived mean for field 2, 11
for f in (2,11):
    z=np.load(R+f'results/production_analysis/flows/B_256_{f}.npz')
    print('archived mean field',f,'my err matrix %.4f mrs %.4f; theirs %.4f %.4f'%(err(W[f,'matrix'],z['mean'])[0],err(W[f,'mrs'],z['mean'])[0],z['pat_matrix'],z['pat_mrs']))
    c=np.concatenate([np.load(p)['coef'][::33][:31].astype(float)*F for p in chains(256,f)])
    m,i,ch=register(c); print(' own mean: rounds',i,ch,'matrix %.4f mrs %.4f'%(err(W[f,'matrix'],m)[0],err(W[f,'mrs'],m)[0]))
low,high=[],[]
thr=(5.775762+6.112754)/2; thr=5.944
ker=np.ones(50)/50; shares=[]
for p in chains(256,2):
    z=np.load(p); k=z['kurt_fixed64']; wm=np.convolve(k,ker,'valid'); shares.append((wm>thr).mean())
    c=z['coef'].astype(float)*F
    # save j is move 10(j+1)-1 ; window starting i -> move i+25
    mv=np.arange(1000)*10+9; ok=(mv>=25)&(mv-25<len(wm)); cl=wm[np.clip(mv-25,0,len(wm)-1)]>thr
    print(p[-16:-4],'mean %.4f'%k.mean(),'high %.4f'%shares[-1], 'saved hi',(cl&ok).sum())
    low.append(c[ok&~cl]); high.append(c[ok&cl])
print('share',np.mean(shares),np.std(shares,ddof=1)/8**.5)
out={}
for nm,g in (('low',low),('high',high)):
    a=np.concatenate(g); print(nm,len(a),[len(x) for x in g])
    for q in (.25,.5,.75):
        idx=((np.arange(240)+q)*len(a)/240).astype(int); m,i,ch=register(a[idx])
        el,tl=err(W[2,'matrix_second'],m); eh,th=err(W[2,'matrix'],m); es,_=err(W[2,'mrs'],m)
        print(nm,q,'rounds',i,'%.1e'%ch,'low pred %.4f high pred %.4f mrs %.4f'%(el,eh,es))
        if q==.5: out[nm]=m; out[nm+'_t']=tl if nm=='low' else th

import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
z=out; INK=__import__('plot_comparison').INK
p_,m_=np.array([[1,-1,0],[1,1,0]])/2**.5; B=pm._basis(np.array([p_,-p_,m_,-m_]))
P=[];E=[]
for nm in('low','high'):
    pair=np.stack([z[nm],z[nm+'_t']]); m=pair[:1]
    t=(m[:,3:8]@pm.TENSOR).reshape(-1,3,3); w,v=np.linalg.eigh(t)
    a,_=pm._orient(m,v[:,:,2],1); b,_=pm._orient(m,v[:,:,0],-1)
    fr=np.stack([(a+b)/2**.5,(b-a)/2**.5,np.cross(a,b)],axis=2)
    q=pm._rotate(pair,np.repeat(fr,2,0)); assert np.allclose(q[0],pm.align(m/F)[0][0],atol=1e-9)
    E.append(np.linalg.norm(q[0]-q[1])/np.linalg.norm(q[0])); P+=list(q); print(nm,E[-1],(q@B.T).round(3))
P=np.array(P); ra=pm._mollweide(P); print(abs(ra).max())
mpl.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","text.color":INK,"font.size":10,"pdf.fonttype":42})
col=mpl.colormaps["RdBu_r"].resampled(1025); no=mpl.colors.Normalize(-2.4,2.4)
fig,ax=plt.subplots(2,2,figsize=(8.9,4.6)); fig.subplots_adjust(left=.17,right=.99,bottom=.17,top=.89,wspace=.05,hspace=.13)
for a,d in zip(ax.flat,ra): pm._panel(a,d,col,no)
for a,t in zip(ax[0],("Conditional HMC mean","Matrix theory")): a.set_title(t,weight="bold",fontsize=12,pad=8)
for a,n,e in zip(ax[:,0],("Low","High"),E):
    a.text(-.05,.58,f"{n} state",transform=a.transAxes,ha="right",va="center",weight="bold",fontsize=11)
    a.text(-.05,.42,f"{e:.2%} error",transform=a.transAxes,ha="right",va="center",fontsize=10)
c=fig.add_axes([.37,.079,.422,.033]); bar=fig.colorbar(mpl.cm.ScalarMappable(cmap=col,norm=no),cax=c,orientation="horizontal",ticks=np.arange(-2,3)); bar.outline.set_linewidth(.4)
fig.text(.34,.094,"Smoothed vorticity",ha="right",va="center")
OUT=Path(R)/'results/production_analysis/figures'; OUT.mkdir(parents=True,exist_ok=True)
fig.savefig(OUT/'field2_states.pdf',dpi=450,metadata={"CreationDate":None})
