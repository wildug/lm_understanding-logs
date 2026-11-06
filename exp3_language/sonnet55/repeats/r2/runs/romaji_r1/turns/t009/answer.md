```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=head(0,3)
Wq,Wk,Wv,Wo=head(3,3)
A=Wk@Wo3          # 64x64
B=Wv3@Wq.T        # 64x64
ev=np.linalg.eigvals(A@B)
idx=np.argsort(-ev.real)
print("eig of induction circuit N=QK(L3H3) OV(L0H3): real parts sorted")
print(ev.real[idx][:40]); print("imag max abs among top 40", np.abs(ev.imag[idx][:40]).max())
print("bottom", ev.real[idx][-10:])
sv=np.linalg.svd(Wq.T@Wk@Wo3@Wv3,compute_uv=False)
print("singular values N:",sv[:40])
# compare: same with other L3 / L2 heads as target and L0H3 as source: eigen real-part stats
print()
for l2 in (1,2,3):
    for h2 in range(6):
        Wq2,Wk2,_,_=head(l2,h2)
        e=np.linalg.eigvals((Wk2@Wo3)@(Wv3@Wq2.T))
        print("L%dH%d via L0H3: sum real %.3f, sum |eig| %.3f, max real %.3f, #real>0.1: %d"%(l2,h2,e.real.sum(),np.abs(e).sum(),e.real.max(),(e.real>0.1).sum()))
# OV of L3H3 restricted to token subspace-- via induction eigenvectors: right eigvecs in input (embedding) space
w,V=np.linalg.eig(Wq.T@Wk@Wo3@Wv3)
order=np.argsort(-w.real)
top=order[:28]
print()
print("top eigenvalues full N (384x384):", np.round(w.real[top],3))
# Save eigenvectors for later? report their dim distribution
Vtop=V[:,top].real
print("eigvec norm", np.linalg.norm(Vtop,axis=0)[:5])
# L3H3 own OV: is it copy-like in the token eigenbasis?  M = Wo@Wv acting on input eigvecs -> compare to input eigvecs
M=Wo@Wv
Q,_=np.linalg.qr(Vtop[:,:24])
Mt=Q.T@M@Q
print("L3H3 OV restricted to induction-token subspace: trace/nuclear %.3f"%(np.trace(Mt)/np.linalg.svd(Mt,compute_uv=False).sum()))
for l in range(4):
    for j in range(6):
        _,_,Wv_,Wo_=head(l,j)
        Mt=Q.T@(Wo_@Wv_)@Q
        print("L%dH%d OV on that subspace: trace/nuc %.3f norm %.3f"%(l,j,np.trace(Mt)/np.linalg.svd(Mt,compute_uv=False).sum(),np.linalg.norm(Mt)))
```