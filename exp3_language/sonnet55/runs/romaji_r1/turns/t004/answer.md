<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
# L0 OV svd: output (left) and input (right) subspaces
U={},
Us={}; Vs={}; Ss={}
for j in range(6):
    q,k,v,o=parts(0,j)
    u,s,vt=np.linalg.svd(o@v)
    Us[j]=u[:,:8]; Vs[j]=vt[:8].T; Ss[j]=s
    print("L0H",j,"OV sv",s[:10], "n>10%:",(s>0.1*s[0]).sum(),"n>25%",(s>0.25*s[0]).sum())
def angles(A,B):
    return np.linalg.svd(A.T@B,compute_uv=False)
print("principal cos between output spaces (top2 dims):")
for a in (1,2,4,5):
    print(a,[angles(Us[a][:,:2],Us[b][:,:2]).round(2) for b in (1,2,4,5)])
print("input spaces (top2):")
for a in (1,2,4,5):
    print(a,[angles(Vs[a][:,:2],Vs[b][:,:2]).round(2) for b in (1,2,4,5)])
# L1 QK: where do top singular vectors lie
Ospace=np.concatenate([Us[j][:,:2] for j in (1,2,4,5)],axis=1)
Qb,_=np.linalg.qr(Ospace)
for l in (1,2,3):
  for j in range(6):
    q,k,v,o=parts(l,j)
    u,s,vt=np.linalg.svd(q.T@k)
    out=[]
    for i in range(3):
        out.append((np.linalg.norm(Qb.T@u[:,i]).round(2), np.linalg.norm(Qb.T@vt[i]).round(2)))
    print(l,j,"sv",s[:3].round(2),"(q-side,k-side) frac in L0H1245 out-space",out)
```