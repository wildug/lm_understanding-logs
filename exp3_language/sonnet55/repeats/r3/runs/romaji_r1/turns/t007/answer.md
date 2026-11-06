<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64
g=W['ln1_w.0']
def mats(j):
    s=slice(j*hd,(j+1)*hd)
    Wq=W['W_q.0'][s]*g; Wk=W['W_k.0'][s]*g; Wv=W['W_v.0'][s]*g; Wo=W['W_o.0'][:,s]
    return Wq.T@Wk/8, Wo@Wv
QK,OV=mats(3)
U,S,Vt=np.linalg.svd(QK); Uo,So,Vo=np.linalg.svd(OV)
def pa(A,B):
    return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
for k in [24,28]:
    print(k,'QK-left vs QK-right',pa(U[:,:k],Vt[:k].T)[:10],'... min',pa(U[:,:k],Vt[:k].T).min())
    print(k,'QK-left vs OV-in',pa(U[:,:k],Vo[:k].T).min(), 'QK-right vs OV-in',pa(Vt[:k].T,Vo[:k].T).min())
# S := orthonormal basis of union of QK-right[:28] and OV-in[:24]
B=np.hstack([Vt[:28].T,Vo[:24].T,U[:,:28]])
Ub,Sb,_=np.linalg.svd(B,full_matrices=False)
print('union sv',np.round(Sb[:50],2))
</parameter>
```