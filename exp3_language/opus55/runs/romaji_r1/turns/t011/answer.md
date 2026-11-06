```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
O={j:colsp(head(0,j)[3]@head(0,j)[2],3) for j in range(6)}
for a in [1,2,4,5]:
    for b in [1,2,4,5]:
        if a<b: print(a,b,np.linalg.svd(O[a][:,:2].T@O[b][:,:2],compute_uv=False))
for j in [1,2,4,5]:
    Wq,Wk,Wv,Wo=head(0,j); OV=Wo@Wv
    print(j,"OV sv",np.linalg.svd(OV,compute_uv=False)[:4])
Fm=np.hstack([colsp(head(0,j)[3]@head(0,j)[2],2) for j in [1,2,4,5]])
U,S,Vt=np.linalg.svd(Fm); print("joint F sv",S)
F=U[:,:4]
# per later head: F-block, keypref
for L in range(1,4):
    b=W[f'ln1_b.{L}']; g=W[f'ln1_w.{L}']
    for j in range(6):
        Wq,Wk,Wv,Wo=head(L,j); s=slice(j*hd,(j+1)*hd)
        QK=Wq.T@Wk/8
        B=F.T@QK@F
        q0=W[f'W_q.{L}'][s]@b; kp=Wk.T@q0/8
        ev=np.linalg.eigvals(B)
        print(f"L{L}H{j} |kp| {np.linalg.norm(kp):.2f} frac kp in F {np.linalg.norm(F.T@kp)**2/np.linalg.norm(kp)**2:.2f}  Fblock eig {np.round(ev,3)}  |B| {np.linalg.norm(B):.3f} |QK| {np.linalg.norm(QK):.3f} topsvQK {np.linalg.svd(QK,compute_uv=False)[0]:.3f}")
```