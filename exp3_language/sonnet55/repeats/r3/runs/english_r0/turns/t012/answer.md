<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
D0=np.diag(W['ln1_w.0'])
for j in [2,3]:
    s=slice(64*j,64*j+64)
    Wv=W['W_v.0'][s]@D0; Wo=W['W_o.0'][:,s]
    print(f"L0H{j} V sv (64):", np.linalg.svd(Wv,compute_uv=False))
    print(f"L0H{j} OV sv (64):", np.linalg.svd(Wo@Wv,compute_uv=False))
    print(f"L0H{j} Wo sv (64):", np.linalg.svd(Wo,compute_uv=False)[:64])
# token-class b-directions of the broad heads: cosines among key dirs
B={}
for j in [0,1,3,4,5]:
    s=slice(64*j,64*j+64)
    M=(W['W_q.0'][s]@D0).T@(W['W_k.0'][s]@D0)/8.0
    u,s_,vt=np.linalg.svd(M); B[j]=(u[:,0],vt[0],s_[0])
js=[0,1,4,5]
print("cos among key-dirs b:"); print(np.array([[B[a][1]@B[b][1] for b in js] for a in js]))
print("cos among query-dirs a:"); print(np.array([[B[a][0]@B[b][0] for b in js] for a in js]))
# second singular directions as well
for j in js:
    s=slice(64*j,64*j+64)
    M=(W['W_q.0'][s]@D0).T@(W['W_k.0'][s]@D0)/8.0
    u,s_,vt=np.linalg.svd(M)
    print(j,"QK sv",s_[:4])
```