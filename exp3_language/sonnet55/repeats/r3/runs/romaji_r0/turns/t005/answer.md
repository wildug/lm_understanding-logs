<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64
def head_mats(l,j):
    sl=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1; Wo=W[f'W_o.{l}'][:,sl]
    return Wq,Wk,Wv,Wo
def topc(v,k=8):
    idx=np.argsort(-np.abs(v))[:k]; return [(int(i),round(float(v[i]),2)) for i in idx]
for j in range(6):
    Wq,Wk,Wv,Wo=head_mats(0,j)
    OV=Wo@Wv; U,S,Vt=np.linalg.svd(OV)
    M=Wq.T@Wk; Um,Sm,Vmt=np.linalg.svd(M)
    print(f"L0H{j} OV sv {S[:4]}")
    for r in range(2):
        print("  OV in-dir",r,topc(Vt[r]),"  out-dir",topc(U[:,r]))
    print("  QK sv",Sm[:3]," q-dir(left)",topc(Um[:,0]),"  k-dir(right)",topc(Vmt[0]))
# are the in-dirs shared across heads 1,2,4,5?
dirs={}
for j in [1,2,4,5]:
    Wq,Wk,Wv,Wo=head_mats(0,j); OV=Wo@Wv; U,S,Vt=np.linalg.svd(OV); dirs[j]=(U[:,:2],Vt[:2])
for a in [1,2,4,5]:
    print(a,[round(float(np.linalg.norm(dirs[a][1]@dirs[b][1].T)),2) for b in [1,2,4,5]],[round(float(np.linalg.norm(dirs[a][0].T@dirs[b][0])),2) for b in [1,2,4,5]])
# rank-1 QK dirs vs OV in-dirs for L0H5
Wq,Wk,Wv,Wo=head_mats(0,5); M=Wq.T@Wk; Um,Sm,Vmt=np.linalg.svd(M); U,S,Vt=np.linalg.svd(Wo@Wv)
print("L0H5 cos(q-dir, OV in)", Um[:,0]@Vt[0], Um[:,0]@Vt[1], " cos(k-dir, OV in)", Vmt[0]@Vt[0], Vmt[0]@Vt[1])
```