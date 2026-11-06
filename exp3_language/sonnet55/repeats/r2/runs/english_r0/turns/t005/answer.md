L0H2 is a sharp, high-rank, rotation-like head, while L0H0, H1 and H5 are rank-1 with a large OV. I'll check the subspace geometry: whether Q and K spaces coincide, what the rank-1 heads read and write, and what L1 keys read.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
def hd(l,j):
    s=slice(j*HD,(j+1)*HD); D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
def angles(A,B):  # orthonormal columns
    return np.linalg.svd(A.T@B,compute_uv=False)
# L0H2 q/k spaces
q,k,v,o=hd(0,2)
M=q.T@k/8
U,S,Vt=np.linalg.svd(M)
for r in [4,8,14]:
    print("L0H2 top",r,"cos of principal angles between Q-space and K-space:",angles(U[:,:r],Vt[:r].T)[:r])
# L0 OV of H0,H1,H5,H4,H3: top singular vectors
ovs={}
for j in range(6):
    q,k,v,o=hd(0,j)
    OV=o@v
    u,s,vt=np.linalg.svd(OV)
    ovs[j]=(u[:,:3],s[:3],vt[:3].T)
    print("L0H%d OV sv"%j, s[:5], " V sv",np.linalg.svd(v,compute_uv=False)[:4])
# cosines between read directions (top-1 right sing vec) among heads
print("read-dir cos (top1) among L0 heads:")
R1=np.array([ovs[j][2][:,0] for j in range(6)]); print(R1@R1.T)
print("write-dir cos (top1):")
W1=np.array([ovs[j][0][:,0] for j in range(6)]); print(W1@W1.T)
print("cos(write_i, read_j):"); print(W1@R1.T)
# QK u/v of rank-1 heads vs read dirs
for j in [0,1,3,4,5]:
    q,k,v,o=hd(0,j); M=q.T@k/8
    U_,S_,Vt_=np.linalg.svd(M)
    print("L0H%d QK query-dir . read dirs:"%j, U_[:,0]@R1.T, " key-dir . read dirs:", Vt_[0]@R1.T, " q.k cos %.2f"%(U_[0]@Vt_[0]))
# L1 K-read direction vs L0 write dirs
for j in range(6):
    q,k,v,o=hd(1,j); M=q.T@k/8
    U_,S_,Vt_=np.linalg.svd(M)
    print("L1H%d key-dir(top1,top2) . L0 write dirs:"%j, Vt_[0]@W1.T, "|", Vt_[1]@W1.T, " query-dir . L0 read dirs", U_[0]@R1.T)
```