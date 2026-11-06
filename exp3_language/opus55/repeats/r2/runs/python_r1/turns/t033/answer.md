```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
Q=rd('W_q',0,1); K=rd('W_k',0,1)
lam,Wv=np.linalg.eig(K@Q.T)
i=np.argmin(np.where(np.abs(lam.imag)<1e-9, lam.real, 0))
print('nyq eig',lam[i])
q=np.real(Q.T@Wv[:,i]); k=np.real(K.T@Wv[:,i])
# right/left eigvecs of Q^T K: right eigvec r satisfies Q^T K r = lam r -> r = Q^T w ... use q as direction (both sides ~ same?)
q/=np.linalg.norm(q)
lamL,WL=np.linalg.eig((K@Q.T).T)
iL=np.argmin(np.where(np.abs(lamL.imag)<1e-9, lamL.real, 0)); kk=np.real(K.T@WL[:,iL]); kk/=np.linalg.norm(kk)
print('cos q-dir vs k-dir',round(abs(q@kk),2))
n=(q+np.sign(q@kk)*kk); n/=np.linalg.norm(n)
for j in range(6):
    A=rd('W_q',0,j).T@rd('W_k',0,j)
    print(f'L0H{j} nyquist form {n@A@n:+.3f}  (q^T A k-dir {q@A@kk:+.3f})')
```