```python
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
HEADS=6; hd=64
od=[21,39,58,99,184,383,5,336]
print("== per head, L0 W_o row norms at outlier dims (rest-mean in last col)")
for j in range(6):
    Wo=W['W_o.0'][:,j*hd:(j+1)*hd]
    rn=np.linalg.norm(Wo,axis=1)
    print("L0H%d"%j, [round(float(rn[d]),2) for d in od], "mean-others %.2f"%np.delete(rn,od).mean())
for l in range(1,4):
    for j in range(6):
        Wo=W[f'W_o.{l}'][:,j*hd:(j+1)*hd]
        rn=np.linalg.norm(Wo,axis=1)
        print("L%dH%d"%(l,j), [round(float(rn[d]),2) for d in od], "mean-others %.2f"%np.delete(rn,od).mean())
print()
print("== ln weights at outlier dims")
for l in range(4):
    print("ln1_w.%d"%l,[round(float(W[f'ln1_w.{l}'][d]),2) for d in od],"ln1_b",[round(float(W[f'ln1_b.{l}'][d]),2) for d in od],"ln2_w",[round(float(W[f'ln2_w.{l}'][d]),2) for d in od],"ln2_b",[round(float(W[f'ln2_b.{l}'][d]),2) for d in od])
print("lnf not available")
print()
print("== read col norms (raw, before ln scaling) at outlier dims: W_q,W_k,W_v per layer (all heads) vs mean")
for l in range(4):
    for nm in ('W_q','W_k','W_v'):
        cn=np.linalg.norm(W[f'{nm}.{l}'],axis=0)
        print("L%d %s"%(l,nm),[round(float(cn[d]),2) for d in od],"mean-others %.2f"%np.delete(cn,od).mean())
    cn=np.linalg.norm(W[f'W_fc.{l}'],axis=0)
    print("L%d W_fc"%l,[round(float(cn[d]),2) for d in od],"mean-others %.2f"%np.delete(cn,od).mean())
print()
print("== L0H5 OV: top singular directions")
j=5
Wv=W['W_v.0'][j*hd:(j+1)*hd]*W['ln1_w.0']; Wo=W['W_o.0'][:,j*hd:(j+1)*hd]
M=Wo@Wv   # 384x384 out x in
U,S,Vt=np.linalg.svd(M)
for k in range(3):
    u=U[:,k]; v=Vt[k]
    print("sv %.2f out top dims"%S[k], np.argsort(-np.abs(u))[:8], np.round(u[np.argsort(-np.abs(u))[:8]],2),"| in top dims",np.argsort(-np.abs(v))[:8],np.round(v[np.argsort(-np.abs(v))[:8]],2))
# cosine similarity between heads within each layer
print()
print("== within-layer cosine similarity of QK matrices (D-scaled) and OV")
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
for l in range(4):
    QKs=[]; OVs=[]
    for j in range(6):
        Wq,Wk,Wv,Wo=head(l,j)
        QKs.append((Wq.T@Wk).ravel()); OVs.append((Wo@Wv).ravel())
    QKs=np.array(QKs); OVs=np.array(OVs)
    def cs(A):
        A=A/np.linalg.norm(A,axis=1,keepdims=True); return A@A.T
    print("L%d QK cos"%l); print(cs(QKs)); print("L%d OV cos"%l); print(cs(OVs))
```