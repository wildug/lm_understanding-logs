```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
U={}; Qd={}; Kd={}; Vin={}
for j in range(6):
    q,k,v,o=H(0,j)
    u,s,vt=np.linalg.svd(o@v); U[j]=u[:,:4]; Vin[j]=vt[:4]
    u2,s2,vt2=np.linalg.svd(q.T@k); Qd[j]=u2[:,0]; Kd[j]=vt2[0]
    print(j, "OV sv",s[:5], "QK sv", s2[:3], "q·k dir cos", float(Qd[j]@Kd[j]))
heads=[1,2,4,5]
print("cos between QK query dirs (abs):")
print(np.array([[abs(Qd[a]@Qd[b]) for b in heads] for a in heads]))
print("cos between QK key dirs:")
print(np.array([[abs(Kd[a]@Kd[b]) for b in heads] for a in heads]))
print("principal cos between OV output top-2 subspaces:")
for a in heads:
    print([np.round(np.linalg.svd(U[a][:,:2].T@U[b][:,:2],compute_uv=False),2) for b in heads])
print("principal cos between OV input top-2 subspaces:")
for a in heads:
    print([np.round(np.linalg.svd(Vin[a][:2]@Vin[b][:2].T,compute_uv=False),2) for b in heads])
print("key dir vs OV input dir overlap:", [np.round(np.linalg.norm(Vin[a][:2]@Kd[a]),2) for a in heads])
print("query dir vs OV input dir overlap:", [np.round(np.linalg.norm(Vin[a][:2]@Qd[a]),2) for a in heads])
# ln bias projection on query dir: query side LN output contains b; 
for a in heads:
    s=slice(a*hd,(a+1)*hd)
    qb=W['W_q.0'][s]@W['ln1_b.0']; kb=W['W_k.0'][s]@W['ln1_b.0']
    print(a,"|q bias|",np.linalg.norm(qb).round(3),"|k bias|",np.linalg.norm(kb).round(3), "|Wq row norms| mean", np.linalg.norm(W['W_q.0'][s]*W['ln1_w.0'],axis=1).mean().round(3))
```