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
OV3=H[0][3][3]@H[0][3][2]
u3,s3,vt3=np.linalg.svd(OV3)
kd={}
for j in range(6):
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); kd[j]=vt[0]
C=vt3[:24].T
print("L0H3 gain on v5 %.2f, v1 %.2f, v2 %.2f, v4 %.2f; mean gain on content dirs %.2f"%tuple([np.linalg.norm(OV3@kd[j]) for j in [5,1,2,4]]+[np.linalg.norm(OV3@C)/np.sqrt(24)]))
for name,vec in [('v5',kd[5]),('v1',kd[1])]:
    m=OV3@vec   # "previous char is class v" feature
    raw=vec
    print(name)
    for l in range(1,4):
        row=[]
        for j in range(6):
            Wq,Wk=H[l][j][0],H[l][j][1]
            avgk=np.linalg.norm(Wk@OV3@C)/np.sqrt(24); avgq=np.linalg.norm(Wq@OV3@C)/np.sqrt(24)
            avgkr=np.linalg.norm(Wk@C)/np.sqrt(24)
            row.append(f"H{j} k-prev {np.linalg.norm(Wk@m)/avgk:.1f} q-prev {np.linalg.norm(Wq@m)/avgq:.1f} k-raw {np.linalg.norm(Wk@raw)/avgkr:.1f}")
        print(f" L{l}:"," | ".join(row))
```