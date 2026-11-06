<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
g0=W['ln1_w.0']
P=np.eye(384)-np.ones((384,384))/384
def blk(name,j): return (W[name][j*hd:(j+1)*hd]*g0)@P
def dirs(M,r):
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:r]
# top directions per head: Q1,K1,V1,V2,V3
D={}
for j in range(H):
    D[(j,'q')]=dirs(blk('W_q.0',j),2); D[(j,'k')]=dirs(blk('W_k.0',j),2); D[(j,'v')]=dirs(blk('W_v.0',j),3)
# L0H3 dominant eigvec of QK
QK3=blk('W_q.0',3).T@blk('W_k.0',3)
ev,evec=np.linalg.eig(QK3); i=np.argmax(ev.real)
a=evec[:,i].real; a/=np.linalg.norm(a)
# left/right
u,s,vt=np.linalg.svd(QK3); print("L0H3 QK sv", s[:5])
qdir3=u[:,0]; kdir3=vt[0]
print("cos(L0H3 q-dir, k-dir)=",qdir3@kdir3)
labels=[]; vecs=[]
for j in [0,1,4,5]:
    for t,r in [('q',1),('k',1),('v',3)]:
        for r_ in range(r):
            labels.append("H%d%s%d"%(j,t,r_)); vecs.append(D[(j,t)][r_])
labels+=['H3q','H3k']; vecs+=[qdir3,kdir3]
V=np.array(vecs); C=np.abs(V@V.T)
print(" "*7+" ".join("%6s"%l for l in labels))
for i,l in enumerate(labels): print("%6s "%l+" ".join("%6.2f"%x for x in C[i]))
# QK of broad heads: left-right top singular vectors (rank-1-ish)
for j in [0,1,4,5]:
    u,s,vt=np.linalg.svd(blk('W_q.0',j).T@blk('W_k.0',j)); print(j,"QK sv",s[:4],"cos(q,k top)=%.2f"%(u[:,0]@vt[0]))
```