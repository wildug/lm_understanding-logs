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
lw=W['ln1_w.0']
Vc=np.concatenate([H[0][0][2],H[0][3][2]])
sv=np.linalg.svd(Vc,compute_uv=False); print("content-heads V sv",np.round(sv[:40],2))
Cfull=np.linalg.svd(Vc,full_matrices=False)[2]
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)
print("broad-heads V sv",np.round(Pb[1][:8],2)); Pb=Pb[2][:3].T
Wfc=W['W_fc.0']*W['ln2_w.0']
for k in [10,20,30]:
    C=Cfull[:k].T
    print(k,"MLP0 read frac of C %.3f (rand %.3f)"%(np.linalg.norm(Wfc@C)**2/np.linalg.norm(Wfc)**2,k/384))
print("MLP0 read frac of Pb %.3f (rand %.3f)"%(np.linalg.norm(Wfc@Pb)**2/np.linalg.norm(Wfc)**2,3/384))
C=Cfull[:20].T
Q,_=np.linalg.qr(np.concatenate([C,Pb],1)); R=np.eye(384)-Q@Q.T
Cq,_=np.linalg.qr(C - Pb@(Pb.T@C))
for j in range(6):
    QK=H[0][j][0].T@H[0][j][1]; t=np.linalg.norm(QK)**2
    names={'C':Cq,'P':Pb}
    out=[]
    for a in names:
        for b in names:
            out.append(f"{a}{b} {np.linalg.norm(names[a].T@QK@names[b])**2/t:.2f}")
    out.append("rest-rest %.2f"%(np.linalg.norm(R@QK@R)**2/t))
    out.append("C->rest %.2f rest->C %.2f P->rest %.2f rest->P %.2f"%(np.linalg.norm(Cq.T@QK@R)**2/t,np.linalg.norm(R@QK@Cq)**2/t,np.linalg.norm(Pb.T@QK@R)**2/t,np.linalg.norm(R@QK@Pb)**2/t))
    print(f"L0H{j}"," ".join(out))
# Pb vs ln1_w top dims
print("Pb top dims:",[ (int(i),round(float(Pb[i,0]),2)) for i in np.argsort(-np.abs(Pb[:,0]))[:5]], "lw there", np.round(lw[np.argsort(-np.abs(Pb[:,0]))[:5]],2))
```