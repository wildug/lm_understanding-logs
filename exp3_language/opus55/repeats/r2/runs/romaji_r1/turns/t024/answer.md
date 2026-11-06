```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topout(M,r): return np.linalg.svd(M)[0][:,:r]
q3,k3,v3,o3=H(0,3); OV3=o3@v3; T=np.linalg.svd(OV3)[2][:18].T
subs={"T":T,"H3o":topout(OV3,18),"H0o":topout(H(0,0)[3]@H(0,0)[2],18)}
for l in range(3):
    subs[f"MLP{l}o"]=topout(W[f'W_proj.{l}'],18)
for l in (1,2):
    for j in range(6): subs[f"L{l}H{j}o"]=topout(H(l,j)[3]@H(l,j)[2],18)
for (l,j) in [(3,3),(3,4),(3,0),(2,4)]:
    q,k,v,o=H(l,j); OV=o@v
    uu,ss,vv=np.linalg.svd(OV)
    top=vv[:10].T
    out=[]
    for nm,S in subs.items():
        if nm.startswith("L") and int(nm[1])>=l: continue
        if nm.startswith("MLP") and int(nm[3])>=l: continue
        out.append(f"{nm}:{np.linalg.norm(S.T@top)/np.sqrt(10):.2f}")
    print(f"L{l}H{j} OV top-10 input dirs in:", " ".join(out), " base", round(np.sqrt(18/384),2))
```