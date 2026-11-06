```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
OV3=H[0][3][3]@H[0][3][2]
C=np.linalg.svd(OV3)[2][:24].T
M0=np.linalg.svd(W['W_proj.0'],full_matrices=False)[0][:,:24]
U,_=np.linalg.qr(np.concatenate([C,M0],1))
rng=np.random.default_rng(3)
Rs=[np.linalg.qr(rng.normal(size=(384,48)))[0] for _ in range(3)]
for l2 in [2,3]:
    for j2 in range(6):
        Wq,Wk=H[l2][j2][0],H[l2][j2][1]
        out=[]
        for l1 in range(1,l2):
            for j1 in range(6):
                OV=H[l1][j1][3]@H[l1][j1][2]
                A=(Wq@U).T@(Wk@OV@U); e=np.linalg.eigvals(A)
                rr=np.mean([np.linalg.norm((Wq@R).T@(Wk@OV@R)) for R in Rs])
                out.append(f"L{l1}H{j1}:{np.linalg.norm(A)/rr:.1f}x{np.sum(e.real)/np.sum(np.abs(e)):+.2f}")
        print(f"L{l2}H{j2}:"," ".join(out))
```