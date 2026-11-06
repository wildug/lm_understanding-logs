<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
d=384; H=6
D0=np.diag(W['ln1_w.0'])
def parts0(j):
    s=slice(64*j,64*j+64)
    return W['W_q.0'][s]@D0, W['W_k.0'][s]@D0, W['W_v.0'][s]@D0, W['W_o.0'][:,s]
U={};V={};S={}
for j in range(H):
    Wq,Wk,Wv,Wo=parts0(j)
    OV=Wo@Wv
    u,s,vt=np.linalg.svd(OV)
    U[j]=u[:,:4];V[j]=vt[:4].T;S[j]=s[:4]
    print(f"L0H{j} OV sv:",s[:5])
# cosine similarity between top output directions and input directions across heads
for nm,X in [("out",U),("in",V)]:
    print("top-1 |cos| of",nm,"directions between heads")
    M=np.array([[abs(X[a][:,0]@X[b][:,0]) for b in range(H)] for a in range(H)])
    print(M)
# top out direction: concentration
for j in [0,1,4,5,3,2]:
    u=U[j][:,0]; idx=np.argsort(-np.abs(u))[:8]
    print(f"L0H{j} out dir top dims",idx, u[idx], "frac energy top8 %.2f"%(np.sum(np.sort(u**2)[::-1][:8])))
    v=V[j][:,0]; idx=np.argsort(-np.abs(v))[:8]
    print(f"L0H{j} in dir top dims",idx, v[idx], "frac energy top8 %.2f"%(np.sum(np.sort(v**2)[::-1][:8])))
b1=W['ln1_b.1']; print("ln1_b.1 outlier dims:", np.argsort(-np.abs(b1))[:8], b1[np.argsort(-np.abs(b1))[:8]])
b2=W['ln1_b.2']; print("ln1_b.2 outlier dims:", np.argsort(-np.abs(b2))[:8], b2[np.argsort(-np.abs(b2))[:8]])
# L1 K reading direction: stacked Wk of L1 heads
Dl1=np.diag(W['ln1_w.1'])
K1=W['W_k.1']@Dl1
u,s,vt=np.linalg.svd(K1)
print("L1 K sv:",s[:12])
for t in range(3):
    print("L1 K top right vec",t,"overlap with L0 out top dirs:", [round(abs(vt[t]@U[j][:,0]),2) for j in range(H)])
```