```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
# A: union of V-input top-2 subspaces of heads 1,2,4,5
M=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); M.append(vt[:2]*s[:2,None])
M=np.vstack(M); u,s,vt=np.linalg.svd(M); print("A sv",s[:5]); A=vt[:3]
# H3 positional QK subspaces
q,k,v,o=H(0,3); u3,s3,vt3=np.linalg.svd(q.T@k)
print("H3 QK sv", s3[:30])
for r in [10,20,30]:
    Pq=u3[:,:r]; Pk=vt3[:r].T
    print(r,"A in H3 query-space:", np.linalg.norm(A@Pq,axis=1).round(2), " key-space:", np.linalg.norm(A@Pk,axis=1).round(2))
# random baseline
R=np.linalg.qr(np.random.randn(384,3))[0].T
print("random baseline r=20:", np.linalg.norm(R@u3[:,:20],axis=1).round(2))
# H3 OV input space
u,s,vt=np.linalg.svd(o@v); print("H3 OV sv",s[:30].round(2))
print("A in H3 OV input (top 28):", np.linalg.norm(A@vt[:28].T,axis=1).round(2))
# overlap H3 QK query space vs H3 OV input space
print("principal cos H3 QK-key space(20) vs OV-in (28):", np.linalg.svd(vt3[:20]@vt[:28].T,compute_uv=False).round(2))
```