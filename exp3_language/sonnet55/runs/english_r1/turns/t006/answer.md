<invoke_placeholder>
</invoke_placeholder>

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
def hs(n,l,j): return W[f"{n}.{l}"][64*j:64*j+64]
P=np.eye(d)-np.ones((d,d))/d
def B(l,j):
    wl=W[f"ln1_w.{l}"]; Q=hs("W_q",l,j)*wl[None,:]@P; K=hs("W_k",l,j)*wl[None,:]@P
    return Q.T@K/8
M0=B(0,2)
U,S,Vt=np.linalg.svd(M0)
for k in [24,40]:
    Sb=np.linalg.svd(np.hstack([U[:,:k],Vt[:k].T]),full_matrices=False)[0][:,:k]  # joint basis approx
    N0=Sb.T@M0@Sb
    print("k",k,"N0 sv:",np.linalg.svd(N0,compute_uv=False)[:k:4], "frac of |M0|^2 captured %.2f"%(np.linalg.norm(N0)**2/np.linalg.norm(M0)**2))
    u,s,vt=np.linalg.svd(N0); R0=u@vt
    pw=lambda n: np.linalg.matrix_power(R0,n) if n>=0 else np.linalg.matrix_power(R0.T,-n)
    deltas=list(range(-2,9))
    print("   delta:      ", deltas)
    for l in range(4):
        for j in range(6):
            Nh=Sb.T@B(l,j)@Sb
            cs=[np.sum(Nh*pw(dd))/(np.linalg.norm(Nh)*np.sqrt(k)+1e-12) for dd in deltas]
            print(f"   L{l}H{j} frac_in_S {np.linalg.norm(Nh)**2/np.linalg.norm(B(l,j))**2:.2f} |", " ".join(f"{c:5.2f}" for c in cs))
```