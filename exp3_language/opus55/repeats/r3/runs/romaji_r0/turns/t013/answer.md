```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True, precision=2)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
OV3=H[0][3][3]@H[0][3][2]
u3,s3,vt3=np.linalg.svd(OV3)
C=vt3[:20].T
Qc,_=np.linalg.qr(C)
M3=OV3@C; Qm,_=np.linalg.qr(M3)
print("L0H3 moved-content subspace overlap with raw content C:",np.round(np.linalg.svd(Qm.T@Qc,compute_uv=False),2))
rng=np.random.default_rng(1)
Wq,Wk,Wv,Wo=H[3][3]
for l1 in range(3):
    for j1 in range(6):
        OV=H[l1][j1][3]@H[l1][j1][2]
        A=(Wq@C).T@(Wk@OV@C); e=np.linalg.eigvals(A)
        R=np.linalg.qr(rng.normal(size=(384,20)))[0]; Ar=(Wq@R).T@(Wk@OV@R)
        print(f"L3H3 q=content, k=moved by L{l1}H{j1}: |A| {np.linalg.norm(A):.2f} rand {np.linalg.norm(Ar):.2f} pos {np.sum(e.real)/np.sum(np.abs(e)):+.2f}")
# OV of L3H3 on content
A=C.T@Wo@Wv@C; e=np.linalg.eigvals(A)
print("L3H3 OV content->content |.| %.2f pos %+.2f; V reads C x%.2f"%(np.linalg.norm(A),np.sum(e.real)/np.sum(np.abs(e)),np.linalg.norm(Wv@Qc)**2/np.linalg.norm(Wv)**2*384/20))
# L3H3 QK spectrum and query/key reading
QK=Wq.T@Wk
print("L3H3 q reads C x%.2f, k reads C x%.2f, k reads L0H3-moved x%.2f, q reads L0H3-moved x%.2f"%(np.linalg.norm(Qc.T@QK)**2/np.linalg.norm(QK)**2*384/20,np.linalg.norm(QK@Qc)**2/np.linalg.norm(QK)**2*384/20,np.linalg.norm(QK@Qm)**2/np.linalg.norm(QK)**2*384/20,np.linalg.norm(Qm.T@QK)**2/np.linalg.norm(QK)**2*384/20))
```