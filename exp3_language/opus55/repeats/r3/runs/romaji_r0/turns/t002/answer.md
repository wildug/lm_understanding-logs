```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
print("Q-comp and V-comp with L0 heads")
for l2 in range(1,4):
    for j2 in range(6):
        Wq,Wk,Wv,Wo=H[l2][j2]; QK=Wq.T@Wk; OV=Wo@Wv
        rq=[comp(QK.T,H[0][j][3]@H[0][j][2]) for j in range(6)]
        rv=[comp(OV,H[0][j][3]@H[0][j][2]) for j in range(6)]
        print(f"L{l2}H{j2} Q",np.round(rq,3)," V",np.round(rv,3))
# L0 OV singular values
for j in range(6):
    s=np.linalg.svd(H[0][j][3]@H[0][j][2],compute_uv=False)
    print(f"L0H{j} OV sv",np.round(s[:8],2))
# blocks of L1 QK in L0-output subspaces (top-5 output dirs of each L0 head)
U={j:np.linalg.svd(H[0][j][3]@H[0][j][2])[0][:,:5] for j in range(6)}
for j2 in range(6):
    QK=H[1][j2][0].T@H[1][j2][1]
    M=np.array([[np.linalg.norm(U[a].T@QK@U[b]) for b in range(6)] for a in range(6)])
    print(f"L1H{j2} block norms (row=query reads L0Ha, col=key reads L0Hb)\n",np.round(M,1))
```