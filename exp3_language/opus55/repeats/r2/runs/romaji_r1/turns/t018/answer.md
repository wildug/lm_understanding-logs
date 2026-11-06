```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); OV3=o3@v3
uo,so,vo=np.linalg.svd(OV3); T=vo[:18].T
q0,k0,v0,o0=H(0,0); OV0=o0@v0
def stats(M):
    ev=np.linalg.eigvals(M); return ev.real.sum()/np.abs(ev).sum(), np.trace(M)/np.linalg.norm(M)
print("head: induction(T q, OV_H3 T key) pos-frac, trace/fro | same-token(T,T) | via H0 OV")
for l in range(1,4):
    for j in range(6):
        q,k,v,o=H(l,j); QK=q.T@k
        Mi=T.T@QK@OV3@T; Ms=T.T@QK@T; M0=T.T@QK@OV0@T
        a=stats(Mi); b=stats(Ms); c=stats(M0)
        print(f"L{l}H{j}: ind {a[0]:+.2f} {a[1]:+.2f} |Mi|={np.linalg.norm(Mi):.2f}  | same {b[0]:+.2f} {b[1]:+.2f} |Ms|={np.linalg.norm(Ms):.2f} | viaH0 {c[0]:+.2f} {c[1]:+.2f} |M0|={np.linalg.norm(M0):.2f}")
# random control: random orthonormal 18-dim subspace instead of T
R=np.linalg.qr(np.random.randn(384,18))[0]
q,k,v,o=H(3,3); QK=q.T@k
print("control L3H3 random subspace:", stats(R.T@QK@OV3@R), stats(R.T@QK@R))
```