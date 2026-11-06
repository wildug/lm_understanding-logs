```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True, precision=2)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
Wfc=W['W_fc.0']*W['ln2_w.0']
uf,sf,vf=np.linalg.svd(Wfc,full_matrices=False)
OV3=H[0][3][3]@H[0][3][2]; u3,s3,vt3=np.linalg.svd(OV3)
kd={}
for j in range(6):
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); kd[j]=vt[0]
for j in [1,2,4,5]:
    print(f"L0H{j} key dir v: |cos| with MLP0 top-6 input dirs",np.round(np.abs(vf[:6]@kd[j]),2)," with L0H3 V-read top-6",np.round(np.abs(vt3[:6]@kd[j]),2), " in L0H3 V-read top20 %.2f"%np.sum((vt3[:20]@kd[j])**2))
# common key subspace of broad heads (2 dims)
K=np.linalg.svd(np.array([kd[j] for j in [1,2,4,5]]).T,full_matrices=False)
print("broad key dirs sv",np.round(K[1],2))
# how strongly is v written/read in the embedding-ish space: lw-scaled q,k,v,fc read of v vs average
for nm,A in [('q0',np.concatenate([H[0][j][0] for j in range(6)])),('k0',np.concatenate([H[0][j][1] for j in range(6)])),('v0',np.concatenate([H[0][j][2] for j in range(6)])),('fc0',Wfc)]:
    avg=np.linalg.norm(A)/np.sqrt(384)
    print(nm,"read of v5 %.2fx, v1 %.2fx, MLP0-top1 %.2fx"%(np.linalg.norm(A@kd[5])/avg,np.linalg.norm(A@kd[1])/avg,np.linalg.norm(A@vf[0])/avg))
print("MLP0 top input dir: in Pb-ish? L0H3 V-read top20 frac %.2f"%np.sum((vt3[:20]@vf[0])**2))
```