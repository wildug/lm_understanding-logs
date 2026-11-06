```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
Wq3,Wk3,Wv3,Wo3=head(0,3); OV3=Wo3@Wv3
Wq,Wk,Wv,Wo=head(3,3)
print("L3H3 Wv sv",np.linalg.svd(Wv,compute_uv=False)[:40])
print("L3H3 Wq sv",np.linalg.svd(Wq,compute_uv=False)[:40])
print("L3H3 Wk sv",np.linalg.svd(Wk,compute_uv=False)[:40])
QK=Wq.T@Wk/8
# full-space induction composite: QK @ OV3 (384x384); its sv
print("QK33@OV3 sv",np.linalg.svd(QK@OV3,compute_uv=False)[:40])
# OV of L3H3
print("L3H3 OV sv",np.linalg.svd(Wo@Wv,compute_uv=False)[:40])
# principal angles: L3H3 V row space vs L0H3 V row space (both token subspaces?)
A=rowsp(Wv3,30); B=rowsp(Wv,30)
print("angles L0H3 Vrow vs L3H3 Vrow:",np.linalg.svd(A.T@B,compute_uv=False))
C=rowsp(Wq,30)
print("angles L0H3 Vrow vs L3H3 Qrow:",np.linalg.svd(A.T@C,compute_uv=False))
```