```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
P3=W['W_proj.3']; P2=W['W_proj.2']; P1=W['W_proj.1']
for r3,r2 in [(28,30),(28,40),(32,50),(36,60),(28,80)]:
    c=np.linalg.svd(colsp(P3,r3).T@colsp(P2,r2),compute_uv=False)
    rng=np.random.default_rng(0)
    A=np.linalg.qr(rng.normal(size=(384,r3)))[0];B=np.linalg.qr(rng.normal(size=(384,r2)))[0]
    cr=np.linalg.svd(A.T@B,compute_uv=False)
    print(f"proj3 {r3} vs proj2 {r2}:",c, " random max",cr[0].round(2))
c=np.linalg.svd(colsp(P3,28).T@colsp(P1,60),compute_uv=False); print("proj3 28 vs proj1 60:",c)
```