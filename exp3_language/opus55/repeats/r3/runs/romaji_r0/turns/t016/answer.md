```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True, precision=2)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)[2][:3].T
OVb=sum(H[0][j][3]@H[0][j][2] for j in [1,2,4,5])
SP=OVb@Pb   # where the "position of v-tokens" lands in residual (3 cols)
print("norms of SP cols",np.round(np.linalg.norm(SP,axis=0),2))
for l in [1,2]:
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        GSS=SP.T@QK@SP; GSP=SP.T@QK@Pb; GPS=Pb.T@QK@SP; GPP=Pb.T@QK@Pb
        print(f"L{l}H{j}  SS {np.round(GSS,1).tolist()}\n      S(q)P(k) {np.round(GSP,1).tolist()}\n      P(q)S(k) {np.round(GPS,1).tolist()}\n      PP {np.round(GPP,2).tolist()}")
```