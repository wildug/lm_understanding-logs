```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
E=np.load('/tmp/E.npy')
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
rows={}
b0=W['ln1_b.0']
for j in range(6):
    s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(0,j)
    r=k.T@(W['W_q.0'][s_]@b0); rows[f"L0H{j} r"]=r@E
    u,s,vt=np.linalg.svd(q.T@k); rows[f"L0H{j} kdir*s"]=s[0]*(vt[0]@E); rows[f"L0H{j} qdir*s"]=s[0]*(u[:,0]@E)
for l in range(1,4):
    b=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(l,j)
        rows[f"L{l}H{j} r"]=(k.T@(W[f'W_q.{l}'][s_]@b))@E
print("token idx:      ", np.arange(26))
for n,vv in rows.items():
    z=(vv-vv.mean())/vv.std()
    print(f"{n:14s}", z.round(1))
```