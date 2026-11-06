<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
def orth_rows(A,k=None):
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    return vt.T  # columns basis of row space
def orth_cols(A):
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    return u
for l in [1,2,3]:
    I=[];O=[];Qs=[];Ks=[]
    for j in range(H):
        q,k,v,o=hm(l,j)
        I.append(orth_rows(v)); O.append(orth_cols(o)); Qs.append(orth_rows(q)); Ks.append(orth_rows(k))
    print("layer",l)
    same=[np.linalg.norm(I[j].T@O[j])**2/64 for j in range(H)]
    print("in/out overlap same head",np.array(same))
    cross=np.array([[np.linalg.norm(I[a].T@I[b])**2/64 for b in range(H)] for a in range(H)])
    print("input-space overlap between heads (V)\n",cross)
    crossq=np.array([[np.linalg.norm(Qs[a].T@Ks[b])**2/64 for b in range(H)] for a in range(H)])
    print("Q-rowspace vs K-rowspace overlap\n",crossq)
    # union dimension of all heads' V input spaces
    Iall=np.hstack(I); sv=np.linalg.svd(Iall,compute_uv=False); print("union V-in sv: ",sv[[0,63,127,191,255,319,383]])
    Oall=np.hstack(O); sv=np.linalg.svd(Oall,compute_uv=False); print("union W_o out sv: ",sv[[0,63,127,191,255,319,383]])
```