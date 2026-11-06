<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
Wq,Wk,Wv,Wo=hm(0,3)
M3=Wq.T@Wk/8
u,s,vt=np.linalg.svd(M3)
k=26
B=np.hstack([u[:,:k],vt[:k].T])
Qb,R=np.linalg.qr(B)
sv=np.linalg.svd(B,compute_uv=False)
print("union basis sv",sv[:5],sv[20:52:3])
# choose T as top-28 of union via SVD
Uu,Su,_=np.linalg.svd(B,full_matrices=False)
T=Uu[:,:30]
PT=T@T.T; PN=np.eye(d)-PT
for j in range(H):
    Wq_,Wk_,Wv_,Wo_=hm(0,j)
    M=Wq_.T@Wk_/8
    tot=np.linalg.norm(M)**2
    f=lambda A: np.linalg.norm(A)**2/tot
    MNN=PN@M@PN
    svN=np.linalg.svd(MNN,compute_uv=False)
    svT=np.linalg.svd(PT@M@PT,compute_uv=False)
    print(f"H{j}: TT {f(PT@M@PT):.2f} TN {f(PT@M@PN):.2f} NT {f(PN@M@PT):.2f} NN {f(MNN):.2f} | NN sv {svN[:5]} | TT sv {svT[:3]}")
    # value input energy
    OV=Wo_@Wv_
    print(f"     OV input energy in T: {np.linalg.norm(OV@PT)**2/np.linalg.norm(OV)**2:.2f}  Wq in T {np.linalg.norm(Wq_@PT)**2/np.linalg.norm(Wq_)**2:.2f} Wk in T {np.linalg.norm(Wk_@PT)**2/np.linalg.norm(Wk_)**2:.2f}")
print("baseline",30/384)
```