```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
massive=[21,99,58,39,184,383]
P=np.eye(384)
for d in massive: P[d,d]=0
def sv(A,k=40): return np.linalg.svd(A,compute_uv=False)[:k]
Wq,Wk,Wv,Wo=hp(0,3); OV03=Wo@Wv
print('OV L0H3', sv(OV03))
Wq,Wk,Wv,Wo=hp(0,0); OV00=Wo@Wv
print('OV L0H0', sv(OV00))
for (l,j) in [(3,3),(3,0),(3,5),(2,4),(1,2)]:
    Wq,Wk,Wv,Wo=hp(l,j)
    M=(Wq.T@Wk/8)@P@OV03
    print(f'L{l}H{j} QK@P@OV03', sv(M))
    print(f'L{l}H{j} OV', sv(Wo@Wv,30))
# random baseline: init-like matrices for OV03 scale
rng=np.random.default_rng(0)
Wvr=rng.normal(0,0.02,(64,384))*W['ln1_w.0']; Wor=rng.normal(0,0.007071,(384,64))
print('init OV sv', sv(Wor@Wvr,5))
```