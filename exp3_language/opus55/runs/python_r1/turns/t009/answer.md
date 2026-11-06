```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
_,_,vt=np.linalg.svd(hd(0,4)[2]); P=vt[:2].T
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
PT=np.linalg.qr(np.hstack([P,T]))[0]; Pc=np.eye(384)-PT@PT.T
for j in [1,5,2,3,0]:
    Wq,Wk,Wv,Wo=hd(0,j); QK=Wq.T@Wk
    tot=fn(QK)**2
    blocks={}
    for a,A in [('P',P),('T',T),('R',Pc)]:
        for b,B in [('P',P),('T',T),('R',Pc)]:
            AA=A if a!='R' else Pc; BB=B if b!='R' else Pc
            blocks[a+b]=fn(AA.T@QK@BB)**2/tot
    print(f'L0H{j} QK energy blocks (query x key):',{k:round(v,3) for k,v in blocks.items()})
    QKr=Pc@QK@Pc; U,S,Vt=np.linalg.svd(QKr)
    k=8; Uq=U[:,:k]; Vk=Vt[:k].T
    print(f'   outside modes: sv',np.round(S[:k],2),' Q-side/K-side subspace overlap (k=8): %.2f'%(fn(Uq.T@Vk)**2/k))
# shared subspace between L0H5 outside-modes and other heads' outside modes
def outmodes(j,k=8):
    Wq,Wk,Wv,Wo=hd(0,j); QKr=Pc@(Wq.T@Wk)@Pc; U,S,Vt=np.linalg.svd(QKr); return U[:,:k],Vt[:k].T
Q5,K5=outmodes(5); Q1,K1=outmodes(1)
print('overlaps outside-modes: Q5K1 %.2f K5Q1 %.2f Q5Q1 %.2f K5K1 %.2f'%(fn(Q5.T@K1)**2/8,fn(K5.T@Q1)**2/8,fn(Q5.T@Q1)**2/8,fn(K5.T@K1)**2/8))
# do L0H5 outside-modes overlap with V-spaces (token content of other heads) or with FC0 input?
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j); _,_,vtv=np.linalg.svd(Wv); V=vtv[:20].T
    print(f'V{j}(20) overlap with Q5out %.2f K5out %.2f'%(fn(V.T@Q5)**2/8, fn(V.T@K5)**2/8))
fc=W['W_fc.0']*W['ln2_w.0']; _,_,vtf=np.linalg.svd(fc); F=vtf[:40].T
print('FC0 top40 overlap with Q5out %.2f K5out %.2f, with T %.2f, with P %.2f'%(fn(F.T@Q5)**2/8, fn(F.T@K5)**2/8, fn(F.T@T)**2/27, fn(F.T@P)**2/2))
# rank of T more carefully: singular values of the token-reading part of all L0 value heads (stack) projected outside P
Vs=np.vstack([hd(0,j)[2] for j in [1,5,2]])
print('stacked V outside P sv',np.round(np.linalg.svd(Vs@(np.eye(384)-P@P.T),compute_uv=False)[:36],2))
```