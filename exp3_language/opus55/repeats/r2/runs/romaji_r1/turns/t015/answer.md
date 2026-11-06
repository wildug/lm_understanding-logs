```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3)
u,s,vt=np.linalg.svd(q3.T@k3)
P=np.linalg.qr(np.hstack([u[:,:24],vt[:24].T]))[0][:,:]   # positional span (both sides)
Pu,Ps,_=np.linalg.svd(P,full_matrices=False); 
T=np.linalg.svd(o3@v3)[2][:18].T
# orthogonalize: T minus P
print("principal cos P vs T:", np.linalg.svd(P.T@T,compute_uv=False).round(2))
# build P (rank 48 maybe) - check its singular values
print("P cols", P.shape)
b=W['ln1_b.0']
for j in range(6):
    s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(0,j); QK=q.T@k
    tot=np.linalg.norm(QK)
    PP=np.linalg.norm(P.T@QK@P)/tot; PT=np.linalg.norm(P.T@QK@T)/tot; TP=np.linalg.norm(T.T@QK@P)/tot; TT=np.linalg.norm(T.T@QK@T)/tot
    r=k.T@(W['W_q.0'][s_]@b)
    OVn=np.linalg.norm(o@v); OVP=np.linalg.norm(o@v@P)/OVn; OVT=np.linalg.norm(o@v@T)/OVn
    print(f"L0H{j}: QK blocks (q-side/k-side) PP {PP:.2f} PT {PT:.2f} TP {TP:.2f} TT {TT:.2f} | keypref r: |r| {np.linalg.norm(r):.3f} inP {np.linalg.norm(P.T@r)/np.linalg.norm(r):.2f} inT {np.linalg.norm(T.T@r)/np.linalg.norm(r):.2f} | OV reads P {OVP:.2f} T {OVT:.2f}")
print("baselines P", np.sqrt(P.shape[1]/384).round(2), "T", np.sqrt(18/384).round(2))
```