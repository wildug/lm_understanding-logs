```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
OV0={j:H[0][j][3]@H[0][j][2] for j in range(6)}
# input (read) directions of each L0 head's OV
Rin={j:np.linalg.svd(OV0[j])[2][:8] for j in range(6)}
Rout={j:np.linalg.svd(OV0[j])[0][:,:3] for j in range(6)}
print("overlap of top-2 READ dirs between broad heads (1,2,4,5)")
for a in [1,2,4,5]:
    print(a,[np.round(np.linalg.svd(Rin[a][:2]@Rin[b][:2].T,compute_uv=False),2).tolist() for b in [1,2,4,5]])
print("overlap of top-2 WRITE dirs")
for a in [1,2,4,5]:
    print(a,[np.round(np.linalg.svd(Rout[a][:,:2].T@Rout[b][:,:2],compute_uv=False),2).tolist() for b in [1,2,4,5]])
# shared write subspace S (top 3 of combined)
S=np.linalg.svd(np.concatenate([OV0[j] for j in [1,2,4,5]],1),full_matrices=False)[0][:,:3]
for l in range(1,4):
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        M=S.T@QK@S
        print(f"L{l}H{j} S-S block\n",np.round(M,1))
# do broad heads read the same dirs that content heads (H0,H3) read?
C=np.linalg.svd(np.concatenate([H[0][0][2],H[0][3][2]]),full_matrices=False)[2][:20]
for j in [1,2,4,5]:
    print(f"L0H{j} top2 read dirs in content-heads' top20 read space:",np.round(np.sum((C@Rin[j][:2].T)**2,0),2))
print("ln1_b.0 norm %.2f; broad read dirs . ln1_b"%np.linalg.norm(W['ln1_b.0']))
</parameter>
```