```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topout(M,r): return np.linalg.svd(M)[0][:,:r].T
w0=W['ln1_w.0']
MB=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); MB.append((u[:,:2]*s[:2]).T)
B=np.linalg.svd(np.vstack(MB))[2][:2]
q3,k3,v3,o3=H(0,3); T=np.linalg.svd(o3@v3)[2][:20]; Tres=np.linalg.qr((T*w0).T)[0].T
subs={"T":Tres,"B":B,"H3o":topout(o3@v3,20),"H0o":topout(H(0,0)[3]@H(0,0)[2],20),"MLP0o":topout(W['W_proj.0'],20),"MLP1o":topout(W['W_proj.1'],20),"MLP2o":topout(W['W_proj.2'],20)}
for l in range(1,3):
    for j in range(6): subs[f"L{l}H{j}o"]=topout(H(l,j)[3]@H(l,j)[2],20)
names=list(subs)
print("rows: head; cols:", names)
for l in range(1,4):
    for j in range(6):
        q,k,v,o=H(l,j)
        out=[]
        for nm in names:
            if nm.startswith("L") and int(nm[1])>=l: continue
            if nm.startswith("MLP") and int(nm[3])>=l: continue
            S=subs[nm]; base=np.sqrt(S.shape[0]/384)
            out.append(f"{nm}:{np.linalg.norm(q@S.T)/np.linalg.norm(q)/base:.1f}/{np.linalg.norm(k@S.T)/np.linalg.norm(k)/base:.1f}/{np.linalg.norm(v@S.T)/np.linalg.norm(v)/base:.1f}")
        print(f"L{l}H{j} (q/k/v ratio to baseline)", " ".join(out))
```