```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); w0=W['ln1_w.0']
u,s,vt=np.linalg.svd(q3.T@k3)
P=np.linalg.qr(np.hstack([u[:,:24],vt[:24].T]))[0]
Pres=np.linalg.qr(P*w0[:,None])[0]       # residual-coord version (x-hat reads -> residual dir scaled by w)
T=np.linalg.svd(o3@v3)[2][:18].T; Tres=np.linalg.qr(T*w0[:,None])[0]
MB=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); uu,ss,vv=np.linalg.svd(o@v); MB.append((uu[:,:2]*ss[:2]).T)
B=np.linalg.svd(np.vstack(MB))[2][:2].T
H3o=np.linalg.svd(o3@v3)[0][:,:18]
print("Pres vs B principal cos", np.linalg.svd(Pres.T@B,compute_uv=False).round(2))
subs={"P":Pres,"T":Tres,"B":B,"H3o":H3o}
for l in range(1,4):
    for j in range(6):
        q,k,v,o=H(l,j); QK=q.T@k; tot=np.linalg.norm(QK)
        line=[]
        for a in subs:
            for c in subs:
                val=np.linalg.norm(subs[a].T@QK@subs[c])/tot
                line.append(f"{a}{c}:{val:.2f}")
        print(f"L{l}H{j}", " ".join(line))
```