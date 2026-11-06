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
B=np.hstack([u[:,:26],vt[:26].T])
Uu,Su,_=np.linalg.svd(B,full_matrices=False)
T=Uu[:,:28]; PT=T@T.T; PN=np.eye(d)-PT
# OV spectrum of L0H0
for j in [0,3]:
    a,b,c,e=hm(0,j); OV=e@c
    print(f"L0H{j} OV sv", np.linalg.svd(OV,compute_uv=False)[:40])
for l in range(1,4):
    print("layer",l)
    for j in range(H):
        Wq_,Wk_,Wv_,Wo_=hm(l,j)
        M=Wq_.T@Wk_/8
        tot=np.linalg.norm(M)**2
        f=lambda A: np.linalg.norm(A)**2/tot
        MNN=PN@M@PN; MTT=PT@M@PT
        svN=np.linalg.svd(MNN,compute_uv=False); svT=np.linalg.svd(MTT,compute_uv=False)
        OV=Wo_@Wv_
        print(f"H{j}: TT {f(MTT):.2f} TN {f(PT@M@PN):.2f} NT {f(PN@M@PT):.2f} NN {f(MNN):.2f} | NN sv {svN[:4]} | TT sv {svT[:4]} | OVin T {np.linalg.norm(OV@PT)**2/np.linalg.norm(OV)**2:.2f} OVout T {np.linalg.norm(PT@OV)**2/np.linalg.norm(OV)**2:.2f}")
```