<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
Dl=[np.diag(W[f'ln1_w.{l}']) for l in range(4)]
def hp(l,j):
    s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]@Dl[l], W[f'W_k.{l}'][s]@Dl[l], W[f'W_v.{l}'][s]@Dl[l], W[f'W_o.{l}'][:,s]
_,_,Wv2,Wo2=hp(0,2)
u,s_,vt=np.linalg.svd(Wv2)
T=vt[:28].T   # token-ish subspace (V-in of L0H2)
print("T sv",s_[:30])
OV2=Wo2@Wv2
def z(C):
    CT=T.T@C@T
    return np.trace(CT)/np.linalg.norm(CT), np.trace(CT)
print("rows: dest head; cols: [self-token match z, via L0H2 (prev-token) z, via L0H3 z]")
for l in range(1,4):
    for h in range(6):
        Wq,Wk,Wv,Wo=hp(l,h)
        M=Wq.T@Wk/8
        zs=z(M)[0]
        z2=z(M@OV2)[0]
        _,_,Wv3,Wo3=hp(0,3)
        z3=z(M@(Wo3@Wv3))[0]
        # also OV of dest head itself: copy-ness through T: x -> OV -> as token in T?
        OVd=Wo@Wv
        zc=z(OVd)[0]
        print(f"L{l}H{h}: self {zs:+.2f}  prev(H2) {z2:+.2f}  H3 {z3:+.2f} | OV-copy on T {zc:+.2f}")
```