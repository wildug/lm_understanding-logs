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
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)[2][:3].T
Wfc=W['W_fc.0']*W['ln2_w.0']
nfc=np.linalg.norm(Wfc)/np.sqrt(384)
kd={}; qd={}
for j in range(6):
    QK=H[0][j][0].T@H[0][j][1]
    u,s,vt=np.linalg.svd(QK)
    kd[j]=vt[0]; qd[j]=u[:,0]
    print(f"L0H{j} s1 {s[0]:.2f}: key dir: MLP0 read {np.linalg.norm(Wfc@vt[0])/nfc:.2f}x avg, in Pb {np.sum((Pb.T@vt[0])**2):.2f}; query dir: MLP0 {np.linalg.norm(Wfc@u[:,0])/nfc:.2f}x, in Pb {np.sum((Pb.T@u[:,0])**2):.2f}")
print("abs cos between key dirs:")
print(np.round(np.abs(np.array([[kd[a]@kd[b] for b in range(6)] for a in range(6)])),2))
print("abs cos between query dirs:")
print(np.round(np.abs(np.array([[qd[a]@qd[b] for b in range(6)] for a in range(6)])),2))
# value read dirs of content heads vs key dirs
for j in [0,3]:
    Rv=np.linalg.svd(H[0][j][2],full_matrices=False)[2][:30]
    print(f"L0H{j} V top30 read space contains key-dir of broad heads:",[round(float(np.sum((Rv@kd[b])**2)),2) for b in range(6)])
# per-direction MLP0 read strength distribution
G=np.linalg.svd(Wfc,compute_uv=False); print("MLP0 sv",G[:40])
```