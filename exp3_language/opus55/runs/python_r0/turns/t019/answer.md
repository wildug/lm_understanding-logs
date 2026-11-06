```python
import numpy as np
from sklearn.decomposition import FastICA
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
print('norms A5 %.1f A1 %.1f'%(np.linalg.norm(A5),np.linalg.norm(A1)))
for nm,A in [('A5',A5),('A1',A1),('A15',np.hstack([A5,A1]))]:
    ica=FastICA(n_components=A.shape[1] if A.shape[1]<=27 else 40,whiten='unit-variance',max_iter=2000,random_state=0)
    Sx=ica.fit_transform(A)   # sources per neuron
    from scipy.stats import kurtosis
    k=kurtosis(Sx,axis=0)
    print(nm,'ICA source kurtosis sorted',np.round(np.sort(k)[::-1],1))
    # random rotation baseline
    R=np.linalg.qr(np.random.default_rng(0).normal(size=(A.shape[1],A.shape[1])))[0]
    Aw=(A-A.mean(0))@np.linalg.inv(np.linalg.cholesky(np.cov(A.T)).T)
    print('  baseline kurtosis of random directions',np.round(np.sort(kurtosis(Aw@R,axis=0))[::-1][:8],1))
```