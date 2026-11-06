The L0 heads 0, 1, 3, 4 and 5 share one read feature and one write feature. I'll test whether that feature lies in the positional subspace identified by L0H2 or outside it, and what the L1 queries read.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
def hd(l,j):
    s=slice(j*HD,(j+1)*HD); D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
q,k,v,o=hd(0,2); M=q.T@k/8
U,S,Vt=np.linalg.svd(M)
P=np.linalg.qr(np.hstack([U[:,:16],Vt[:16].T]))[0]   # span (<=32 dims) of L0H2's Q/K subspaces
print("P dim",P.shape)
def frac(x): return np.linalg.norm(P.T@x)**2/np.linalg.norm(x)**2
for j in range(6):
    qq,kk,vv,oo=hd(0,j)
    u,s,vt=np.linalg.svd(oo@vv)
    uq,sq,vtq=np.linalg.svd(qq.T@kk/8)
    print("L0H%d read-dir frac in P %.2f | write-dir frac in P %.2f | query-dir frac in P %.2f key-dir frac in P %.2f"%(j,frac(vt[0]),frac(u[:,0]),frac(uq[:,0]),frac(vtq[0])))
# energy of Wq,Wk,Wv inputs of each L0 head within P
for j in range(6):
    qq,kk,vv,oo=hd(0,j)
    print("L0H%d energy-in-P: Wq %.2f Wk %.2f Wv %.2f (P dim/384=%.2f)"%(j,np.linalg.norm(qq@P)**2/np.linalg.norm(qq)**2,np.linalg.norm(kk@P)**2/np.linalg.norm(kk)**2,np.linalg.norm(vv@P)**2/np.linalg.norm(vv)**2,P.shape[1]/384))
# top coordinates of shared read direction (L0H5 read dir) and write dir
qq,kk,vv,oo=hd(0,5); u,s,vt=np.linalg.svd(oo@vv)
r=vt[0]; w=u[:,0]
idx=np.argsort(-np.abs(r))[:10]; print("read dir top coords",idx,r[idx], "ln1_w there",W['ln1_w.0'][idx])
idx=np.argsort(-np.abs(w))[:10]; print("write dir top coords",idx,w[idx])
print("participation ratio read %.1f write %.1f"%(1/np.sum(r**4),1/np.sum(w**4)))
# L1 query subspace: what do queries read? frac in P
for j in range(6):
    qq,kk,vv,oo=hd(1,j); uq,sq,vtq=np.linalg.svd(qq.T@kk/8)
    print("L1H%d top query dirs frac in P:"%j,[round(frac(uq[:,i]),2) for i in range(3)], "key dirs:",[round(frac(vtq[i]),2) for i in range(3)])
# L1 query dir vs shared read dir r, and L1 query dir vs W (L0 write) 
for j in range(6):
    qq,kk,vv,oo=hd(1,j); uq,sq,vtq=np.linalg.svd(qq.T@kk/8)
    print("L1H%d query top1 . r = %.2f, top2 . r = %.2f"%(j,uq[:,0]@r,uq[:,1]@r))
```