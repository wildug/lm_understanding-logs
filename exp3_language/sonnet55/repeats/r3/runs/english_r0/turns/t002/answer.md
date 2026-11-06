
<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384; H=6; hd=64
w=W['ln1_w.0']
print("ln1_w.0 sorted desc first 80:", np.sort(np.abs(w))[::-1][:80])
print("count |w|>0.5:", (np.abs(w)>0.5).sum(), ">0.2:", (np.abs(w)>0.2).sum(), ">0.05:", (np.abs(w)>0.05).sum())
D=np.diag(w)
for nm in ["W_q","W_k","W_v"]:
    A=W[f"{nm}.0"]@D
    sv=np.linalg.svd(A,compute_uv=False)
    print(nm,"sv top 60:",sv[:60])
# per-head singular values of effective QK
for j in range(H):
    s=slice(64*j,64*j+64)
    Wq=W['W_q.0'][s]@D; Wk=W['W_k.0'][s]@D
    M=Wq.T@Wk/8.0
    sv=np.linalg.svd(M,compute_uv=False)
    print("L0H%d QK sv top 12:"%j, sv[:12], "fro %.2f"%np.linalg.norm(M))
    Wv=W['W_v.0'][s]@D
    print("   V sv top 8:", np.linalg.svd(Wv,compute_uv=False)[:8])
```