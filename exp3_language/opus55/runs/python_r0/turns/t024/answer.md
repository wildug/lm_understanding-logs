```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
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
alive=np.linalg.norm(Wf,axis=1)>0.8
print('alive',alive.sum())
def ica_dirs(A,seed=0):
    ica=FastICA(n_components=27,whiten='unit-variance',max_iter=5000,tol=1e-6,random_state=seed)
    S=ica.fit_transform(A)
    M=ica.mixing_  # A ≈ S M^T + mean
    k=kurtosis(S,axis=0)
    # token vectors t ∝ columns of inv(M).T ; directions in T coords
    tok=np.linalg.inv(M).T   # columns? we want t_c with M^T t_c = e_c => t_c = inv(M^T) e_c = column c of inv(M).T... 
    tok=np.linalg.inv(M.T)
    tok=tok/np.linalg.norm(tok,axis=0)
    return tok,k
t5,k5=ica_dirs(A5[alive]); t1,k1=ica_dirs(A1[alive]); tb,kb=ica_dirs(np.vstack([A5[alive],A1[alive]]))
print('kurt5',np.round(np.sort(k5)[::-1],0)); print('kurt1',np.round(np.sort(k1)[::-1],0)); print('kurtboth',np.round(np.sort(kb)[::-1],0))
C=np.abs(t5.T@t1)
print('for each A5 token dir, best |cos| with A1 token dirs:',np.round(np.sort(C.max(1))[::-1],2))
C2=np.abs(t5.T@tb); print('A5 vs both:',np.round(np.sort(C2.max(1))[::-1],2))
t5b,_=ica_dirs(A5[alive],seed=3); print('A5 seed stability:',np.round(np.sort(np.abs(t5.T@t5b).max(1))[::-1],2))
```