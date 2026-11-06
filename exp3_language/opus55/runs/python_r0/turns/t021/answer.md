```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
Wf=W['W_fc.0']*W['ln2_w.0']
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
A5=Wf@OVh(5)@T; A1=Wf@OVh(1)@T
for nm,A in [('A5',A5),('A1',A1)]:
    n=np.linalg.norm(A,axis=1); print(nm,'neuron norm quantiles',np.round(np.quantile(n,[0.1,0.5,0.9,0.99]),2))
    idx=n>np.quantile(n,0.5)
    An=A[idx]/n[idx,None]
    C=An@An.T; np.fill_diagonal(C,0)
    mx=C.max(1); print('  max cos to another neuron quantiles',np.round(np.quantile(mx,[0.1,0.5,0.9]),2),' (random 27-dim baseline ~',round(float(np.sqrt(2*np.log(len(An))/27)),2),')')
    # spectral look: eigen of An^T An
    ev=np.linalg.eigvalsh(An.T@An)[::-1]; print('  second moment eig',np.round(ev[:10],1),'...',np.round(ev[-3:],1))
```