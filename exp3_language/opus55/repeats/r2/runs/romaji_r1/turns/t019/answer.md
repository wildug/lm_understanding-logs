```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); OV3=o3@v3
q0,k0,v0,o0=H(0,0); OV0=o0@v0
q,k,v,o=H(3,3); QK33=q.T@k
print("OV3 sv:", np.linalg.svd(OV3,compute_uv=False)[:40])
print("OV0 sv:", np.linalg.svd(OV0,compute_uv=False)[:40])
Mi=QK33@OV3
print("QK(L3H3)@OV3 sv:", np.linalg.svd(Mi,compute_uv=False)[:40])
# induction matrix restricted: eigenvalues of Mi
ev=np.linalg.eigvals(Mi); idx=np.argsort(-np.abs(ev))
print("eig Mi top:", " ".join(f"{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}" for e in ev[idx[:40]]))
```