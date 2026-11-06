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
C=vt3[:20].T            # content read by L0H3 (current-token content)
O3=u3[:,:20]*s3[:20]    # where L0H3 writes it (moved content), scaled
Cmoved=OV3@C            # moved version of C
rng=np.random.default_rng(0)
for l in range(1,4):
    for j in range(6):
        Wq,Wk=H[l][j][0],H[l][j][1]
        A=(Wq@C).T@(Wk@Cmoved)   # query current content x key moved content (induction-like)
        B=(Wq@C).T@(Wk@C)        # query content x key content (same char)
        ea=np.linalg.eigvals(A); eb=np.linalg.eigvals(B)
        R=np.linalg.qr(rng.normal(size=(384,20)))[0]
        Ar=(Wq@R).T@(Wk@OV3@R)
        print(f"L{l}H{j} induction-like |A| {np.linalg.norm(A):5.2f} (rand {np.linalg.norm(Ar):5.2f}) pos {np.sum(ea.real)/np.sum(np.abs(ea)):+.2f} tr {np.trace(A):+.2f} | same-char |B| {np.linalg.norm(B):5.2f} pos {np.sum(eb.real)/np.sum(np.abs(eb)):+.2f}")
```