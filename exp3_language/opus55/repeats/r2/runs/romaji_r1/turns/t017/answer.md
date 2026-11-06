```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3)
u,s,vt=np.linalg.svd(q3.T@k3)
P=np.linalg.qr(np.hstack([u[:,:16],vt[:16].T]))[0]
T=np.linalg.svd(o3@v3)[2][:18].T
MB=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); uu,ss,vv=np.linalg.svd(o@v); MB.append((uu[:,:2]*ss[:2]).T)
B=np.linalg.svd(np.vstack(MB))[2][:2].T
H3o=np.linalg.svd(o3@v3)[0][:,:18]
print("P vs B", np.linalg.svd(P.T@B,compute_uv=False).round(2), " P vs T", np.linalg.svd(P.T@T,compute_uv=False).round(2)[:6], " H3o vs T", np.linalg.svd(H3o.T@T,compute_uv=False).round(2)[:6], "H3o vs P", np.linalg.svd(H3o.T@P,compute_uv=False).round(2)[:6])
# remove B from P
P2=P-B@(B.T@P); P2=np.linalg.svd(P2,full_matrices=False)[0][:,:30]
subs={"P":P2,"T":T,"B":B,"H3o":H3o}
dims={k:v.shape[1] for k,v in subs.items()}
print(dims)
for l in range(1,4):
    for j in range(6):
        q,k,v,o=H(l,j); QK=q.T@k; tot=np.linalg.norm(QK)
        line=[]
        for a in subs:
            for c in subs:
                val=np.linalg.norm(subs[a].T@QK@subs[c])/tot
                base=np.sqrt(dims[a]*dims[c])/384
                line.append(f"{a}{c}:{val/base:.1f}")
        print(f"L{l}H{j}", " ".join(line))
```