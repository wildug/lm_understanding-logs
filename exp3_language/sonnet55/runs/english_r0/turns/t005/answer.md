<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
g0=W['ln1_w.0']
P = np.eye(384)-np.ones((384,384))/384
def blk(name,j): return (W[name][j*hd:(j+1)*hd]*g0)@P
def rsub(M,r):
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:r].T, s
print("L0 per-head spectra (singular values of Wq,Wk,Wv blocks, top 40 sampled)")
for j in range(H):
    for nm in ['W_q.0','W_k.0','W_v.0']:
        u,s=rsub(blk(nm,j),1)
        print(j,nm,s[[0,1,2,3,5,8,12,16,20,24,28,32,40,48,63]])
print("overlap of subspaces (fraction): QK-union(top r) vs V(top r)")
for j in range(H):
    Vq,sq=rsub(blk('W_q.0',j),24); Vk,sk=rsub(blk('W_k.0',j),24); Vv,sv=rsub(blk('W_v.0',j),24)
    Uqk,_,_=np.linalg.svd(np.hstack([Vq,Vk]),full_matrices=False)
    # basis for union: keep dims with sv>0.3
    uu,ss,_=np.linalg.svd(np.hstack([Vq,Vk]),full_matrices=False)
    B=uu[:,ss>0.3]
    ov=np.linalg.norm(B.T@Vv)**2/24
    ovq=np.linalg.norm(Vq.T@Vv)**2/24
    ovk=np.linalg.norm(Vk.T@Vv)**2/24
    ovqk=np.linalg.norm(Vq.T@Vk)**2/24
    print(j,"dimUnion",B.shape[1],"V in QKunion %.2f  V~Q %.2f V~K %.2f Q~K %.2f (random=%.2f)"%(ov,ovq,ovk,ovqk,24/384))
# big picture: Q/K overlap across heads, V overlap across heads, using top-12 dirs
def top(M,r): return rsub(M,r)[0]
print("V-subspace(top 4) overlap between heads")
Vs=[top(blk('W_v.0',j),4) for j in range(H)]
print(np.array([[np.linalg.norm(Vs[a].T@Vs[b])**2/4 for b in range(H)] for a in range(H)]))
```