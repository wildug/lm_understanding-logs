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
print("L0H3 OV sv",s3[:40])
Wq,Wk=H[3][3][0],H[3][3][1]
for k in [20,30,40,64]:
    C=vt3[:k].T
    A=(Wq@C).T@(Wk@OV3@C)
    Sy=(A+A.T)/2
    e=np.sort(np.linalg.eigvalsh(Sy))[::-1]
    print(k,"sym eig top:",np.round(e[:32],2)," min:",np.round(e[-4:],2))
# Also the induction QK in full: Wq^T Wk @ OV3  -> 384x384; its eigenvalues
M=(Wq.T@Wk)@OV3
ev=np.linalg.eigvals(M); ev=ev[np.argsort(-np.abs(ev))]
print("eig of QK3_3 @ OV0_3 top 40:",np.round(ev[:40].real,2))
print("imag:",np.round(ev[:40].imag,2))
```