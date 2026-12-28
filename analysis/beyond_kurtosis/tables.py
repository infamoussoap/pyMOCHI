"""Print the comparison tables with res/*.npz in the working directory."""
import numpy as np, sys, os

NS=[int(n) for n in sys.argv[1:]] or [96,128]; err={}
for N in NS:
    R=[dict(np.load(f'res/{N}_{s}.npz')) for s in range(1,17)]; g=lambda k:np.array([r[k] for r in R]); e={}
    tv=lambda k:np.array([.5*(abs(r['share_'+k]-r['share_s']).sum()+abs(r['share_'+k].sum()-r['share_s'].sum())) for r in R])
    for k in('matrix','mrs'):
        e[k]=dict(kurtosis=abs(g('kurt_'+k)-g('kurt')),pos=abs(g('max_'+k)-g('max_s')),neg=abs(g('min_'+k)-g('min_s')),energy=tv(k),pattern=g('pat_'+k),pos_mean=abs(g('max_'+k)-g('max_m')),neg_mean=abs(g('min_'+k)-g('min_m')))
    err[N]=e
    print('\nN',N,' floor(half diff of starts) mean %.3f max %.3f'%(g('floor').mean(),g('floor').max()),'spread %.3f'%g('spread').mean(),'corr %.3f'%np.mean([r['corr'].mean() for r in R]))
    print('levels: pos s/matrix/mrs %.2f %.2f %.2f (mean pattern %.2f) | neg %.2f %.2f %.2f (%.2f)'%(g('max_s').mean(),g('max_matrix').mean(),g('max_mrs').mean(),g('max_m').mean(),g('min_s').mean(),g('min_matrix').mean(),g('min_mrs').mean(),g('min_m').mean()))
    for q in e['mrs']: a,b=e['matrix'][q],e['mrs'][q]; print('  %-9s matrix %.4f (max %.3f f%d)  MRS %.4f  ratio %.1f  closer in %d/16'%(q,a.mean(),a.max(),a.argmax()+1,b.mean(),b.mean()/a.mean(),(a<b).sum()))
    if '-v' in os.environ.get('V',''):
        for s,r in enumerate(R,1): print(s,'floor %.3f conv %.0e'%(r['floor'],r['conv']),*['%s %.3f/%.3f'%(q,e['matrix'][q][s-1],e['mrs'][q][s-1]) for q in('pos','neg','energy','pattern')],'share2 %.3f %.3f %.3f'%(r['share_s'][0],r['share_matrix'][0],r['share_mrs'][0]), 'max %.2f %.2f %.2f min %.2f %.2f %.2f'%(r['max_s'],r['max_matrix'],r['max_mrs'],r['min_s'],r['min_matrix'],r['min_mrs']))
if 96 in err and 128 in err:
    print('\nchange 96->128')
    for q in err[96]['mrs']:
        for k in('matrix','mrs'): d=err[128][k][q]-err[96][k][q]; print('  %-9s %-6s %+.4f (se %.4f)'%(q,k,d.mean(),d.std(ddof=1)/4))
