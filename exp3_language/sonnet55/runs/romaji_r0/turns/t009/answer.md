```python
import numpy as np
hd=64
def mats(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s_]*g, W[f'W_k.{l}'][s_]*g, W[f'W_v.{l}'][s_]*g, W[f'W_o.{l}'][:,s_]
OV={};QK={}
for l in range(4):
    for j in range(6):
        q,k,v,o=mats(l,j); OV[(l,j)]=o@v; QK[(l,j)]=q.T@k/8
rng=np.random.default_rng(1)
def zscore(r_, w, X, nperm=300):
    U,S,Vt=np.linalg.svd(OV[w]); r=r_
    u=U[:,:r]; v=Vt[:r].T; s=S[:r]
    Mx=v.T@QK[X]@u          # (r,r): v_a^T QK u_b
    act=(s*np.diag(Mx)).sum()
    vals=[]
    for _ in range(nperm):
        p=rng.permutation(r)
        vals.append((s*Mx[np.arange(r),p]).sum())
    vals=np.array(vals)
    return (act-vals.mean())/vals.std(), act
readers=[(l,j) for l in range(1,4) for j in range(6)]
for w in [(0,3),(0,0),(1,0),(1,1),(1,2),(1,3),(1,4),(1,5)]:
    out=[]
    for X in readers:
        if X[0]<=w[0]: continue
        z,a=zscore(20,w,X)
        out.append("L%dH%d:%5.1f"%(X[0],X[1],z))
    print("writer L%dH%d r=20 z-scores:"%w," ".join(out))
# distance-0 same-token style test: reader QK on writer's input space v_k with u_k=v_k? use OV of own heads token subspace: pair v_k with v_k
print("same-subspace match (v_a^T QK v_a) for token subspace of L0H3 input:")
U,S,Vt=np.linalg.svd(OV[(0,3)]); v=Vt[:20].T; u=U[:,:20]
for X in readers:
    Mx=v.T@QK[X]@v; Mu=u.T@QK[X]@u
    print(X,"tr(vQKv)/nuc %.2f  tr(uQKu)/nuc %.2f  fro v %.3f u %.3f"%(np.trace(Mx)/np.linalg.svd(Mx,compute_uv=False).sum(),np.trace(Mu)/np.linalg.svd(Mu,compute_uv=False).sum(),np.linalg.norm(Mx),np.linalg.norm(Mu)))
```