```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
w=W['ln1_w.0']; b=W['ln1_b.0']
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
M=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); M.append(vt[:2]*s[:2,None])
u,s,vt=np.linalg.svd(np.vstack(M)); A=vt[:2]
q3,k3,v3,o3=H(0,3); u3,s3,vt3=np.linalg.svd(o3@v3); T=vt3[:20]   # proxy token space
for j in range(6):
    s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(0,j)
    qb=W['W_q.0'][s_]@b; kb=W['W_k.0'][s_]@b; vb=W['W_v.0'][s_]@b
    r=k.T@qb   # key preference vector (in x-hat space)
    QK=q.T@k; uu,ss,vv=np.linalg.svd(QK)
    print(f"L0H{j}: |r|={np.linalg.norm(r):.3f} r in A {np.linalg.norm(A@r)/np.linalg.norm(r):.2f} r in T {np.linalg.norm(T@r)/np.linalg.norm(r):.2f}; QKsv0={ss[0]:.2f} qdir inA {np.linalg.norm(A@uu[:,0]):.2f} inT {np.linalg.norm(T@uu[:,0]):.2f}; kdir inA {np.linalg.norm(A@vv[0]):.2f} inT {np.linalg.norm(T@vv[0]):.2f}; r.kdir {abs(r@vv[0])/np.linalg.norm(r):.2f}; |o vb|={np.linalg.norm(o@vb):.2f}")
print("ln1_b.0 direction in A:", (A@b/np.linalg.norm(b)).round(3), "|b|", np.linalg.norm(b).round(3))
```