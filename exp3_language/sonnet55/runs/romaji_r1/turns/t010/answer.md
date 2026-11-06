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
# 2D out basis from stacking H1,2,4,5 OVs
ovs=[]
for j in (1,2,4,5):
    q,k,v,o=parts(0,j); ovs.append(o@v)
tot=sum(ovs)
u,s,vt=np.linalg.svd(np.concatenate(ovs,axis=1))
B=u[:,:3]; print("stacked out sv",s[:5])
u2,s2,vt2=np.linalg.svd(np.concatenate(ovs,axis=0))
Bi=vt2[:3].T; print("stacked in sv",s2[:5])
print("in-space vs out-space overlap (2D):",np.linalg.norm(B[:,:2].T@Bi[:,:2])**2/2, " (3D):",np.linalg.norm(B.T@Bi)**2/3)
for j,ovm in zip((1,2,4,5),ovs):
    M=Bi[:,:2].T@ovm@Bi[:,:2]
    print("L0H%d OV on 2D in-basis:"%j,M.round(2).tolist(),"eig",np.linalg.eigvals(M).round(2))
    M2=B[:,:2].T@ovm@Bi[:,:2]
    print("   out-basis x in-basis:",M2.round(2).tolist())
# QK of later heads restricted to out-space 2D
for l in (1,2,3):
    for j in range(6):
        q,k,v,o=parts(l,j); QK=q.T@k
        M=B[:,:2].T@QK@B[:,:2]
        ev=np.linalg.eigvals(M)
        print("L%dH%d QK on 2D-out: eig"%(l,j),ev.round(2)," M=",M.round(1).tolist())
```