<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
g0=W['ln1_w.0']
P=np.eye(384)-np.ones((384,384))/384
# embedding+pos subspace estimate E from L0 qkv input
M0=np.vstack([W[f'W_{n}.0']*g0 for n in 'qkv'])@P
u,s,vt=np.linalg.svd(M0,full_matrices=False)
E=vt[:60].T   # 384x60
def blocks(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s_]*g, W[f'W_k.{l}'][s_]*g, W[f'W_v.{l}'][s_]*g, W[f'W_o.{l}'][:,s_]
def colspace(l,j,thr=0.15):
    Wq,Wk,Wv,Wo=blocks(l,j); u,s,vt=np.linalg.svd(Wo@Wv,full_matrices=False)
    r=int((s>thr*s[0]).sum()); return u[:,:r], r
print("Fraction of Q/K/V input energy of each head in E60 (random baseline %.3f)"%(60/384))
for l in range(1,4):
    for j in range(H):
        Wq,Wk,Wv,Wo=blocks(l,j)
        f=[np.linalg.norm(M@E)**2/np.linalg.norm(M)**2 for M in (Wq,Wk,Wv)]
        print("L%dH%d  Q %.2f K %.2f V %.2f"%(l,j,*f))
# L3H0, L3H1 positive eigenspace of sym(QK) -> overlap with upstream colspaces and E
for (l,j) in [(3,0),(3,1),(2,1),(2,0)]:
    Wq,Wk,Wv,Wo=blocks(l,j); QK=Wq.T@Wk; S=(QK+QK.T)/2
    w,V=np.linalg.eigh(S)
    pos=V[:,w>0.25*w.max()]; 
    print("\nL%dH%d sym-QK: #pos eig >25%% max: %d, top eigs %s ; most negative %s"%(l,j,pos.shape[1], w[::-1][:8], w[:4]))
    fE=np.linalg.norm(E.T@pos)**2/pos.shape[1]
    print(" frac pos-eigenspace in E60 %.2f"%fE)
    row=[]
    for (l1,j1) in [(a,b) for a in range(l) for b in range(H)]:
        Uc,r=colspace(l1,j1)
        row.append("L%dH%d(r%d):%.2f"%(l1,j1,r,np.linalg.norm(Uc.T@pos)**2/pos.shape[1]))
    print(" ".join(row))
```