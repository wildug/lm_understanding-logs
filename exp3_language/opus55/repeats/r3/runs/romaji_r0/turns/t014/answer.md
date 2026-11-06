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
C=np.linalg.svd(OV3)[2][:20].T
rng=np.random.default_rng(2)
Rs=[np.linalg.qr(rng.normal(size=(384,20)))[0] for _ in range(3)]
OVs={(l,j):H[l][j][3]@H[l][j][2] for l in range(3) for j in range(6)}
for l2 in range(1,4):
    for j2 in range(6):
        Wq,Wk=H[l2][j2][0],H[l2][j2][1]
        out=[]
        for (l1,j1),OV in OVs.items():
            if l1>=l2: continue
            A=(Wq@C).T@(Wk@OV@C); e=np.linalg.eigvals(A)
            rr=np.mean([np.linalg.norm((Wq@R).T@(Wk@OV@R)) for R in Rs])
            ratio=np.linalg.norm(A)/rr; pos=np.sum(e.real)/np.sum(np.abs(e))
            if ratio>2 and pos>0.3: out.append(f"L{l1}H{j1}:{ratio:.1f}x,{pos:+.2f}")
        print(f"L{l2}H{j2}:", " ".join(out) if out else "-")
```