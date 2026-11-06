Layer 0 heads 0, 1 and 5 have near-rank-1 QK and large OV. Layer 1 heads all look alike. Now I'll compute composition scores between earlier-head outputs and later-head Q, K and V inputs, plus the symmetric part of each QK.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
def head(l,j):
    s=slice(j*HD,(j+1)*HD)
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
H={(l,j):head(l,j) for l in range(4) for j in range(6)}
def comp(a,b,kind):
    Wo=H[a][3]
    idx={'q':0,'k':1,'v':2}[kind]
    M=H[b][idx]@Wo
    return np.linalg.norm(M)/(np.linalg.norm(H[b][idx])*np.linalg.norm(Wo))
for kind in 'qkv':
    print("=== composition",kind,"(rows: later head, cols: earlier head L0H0..L2H5)")
    for lb in range(1,4):
        for jb in range(6):
            row=[comp((la,ja),(lb,jb),kind) for la in range(lb) for ja in range(6)]
            print("L%dH%d"%(lb,jb)," ".join("%.2f"%r for r in row))
print("random baseline ~",1/np.sqrt(384))
print("=== QK symmetric fraction and eig of sym part")
for l in range(4):
    for j in range(6):
        q,k,v,o=H[(l,j)]
        M=q.T@k/8
        S=(M+M.T)/2; A=(M-M.T)/2
        ev=np.linalg.eigvalsh(S)
        print(l,j,"symfrac %.2f"%(np.linalg.norm(S)**2/np.linalg.norm(M)**2), "top pos eig",ev[-3:][::-1],"top neg eig",ev[:3])
```