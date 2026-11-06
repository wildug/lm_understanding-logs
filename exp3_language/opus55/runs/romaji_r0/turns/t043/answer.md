```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
Wfc=W['W_fc.0']*W['ln2_w.0']
uq3,_,vk3=np.linalg.svd(QKl(0,3)); uq0,_,vk0=np.linalg.svd(QKl(0,0))
Pos=orth(np.hstack([uq3[:,:30],vk3[:30].T,uq0[:,:10],vk0[:10].T]),40)
O3=np.linalg.svd(OVl(0,3))[0][:,:30]; O0=np.linalg.svd(OVl(0,0))[0][:,:20]
Fo=orth(np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]]),3)
Excl=orth(np.hstack([Pos,O3,O0,Fo]),93)
Wr=Wfc-(Wfc@Excl)@Excl.T
_,sr,vr=np.linalg.svd(Wr,full_matrices=False)
T=vr[:30].T
X=Wfc@T
nrm=np.linalg.norm(X,axis=1)
sel=np.argsort(-nrm)[:600]
Xn=X[sel]/nrm[sel,None]
C=Xn@Xn.T
# greedy clustering with threshold
for th in [0.6,0.7,0.8]:
    remaining=set(range(len(sel))); clusters=[]
    order=list(range(len(sel)))
    while remaining:
        # pick point with most neighbors among remaining
        rem=np.array(sorted(remaining))
        nb=(C[np.ix_(rem,rem)]>th).sum(1)
        i=rem[np.argmax(nb)]
        members=[r for r in rem if C[i,r]>th]
        clusters.append(len(members))
        remaining-=set(members)
    cl=np.array(clusters)
    print(th,'clusters with >=5:',(cl>=5).sum(),' >=3:',(cl>=3).sum(),' sizes:',sorted(cl[cl>=3],reverse=True))
```