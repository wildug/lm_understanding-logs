```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
lw=W['ln1_w.0']
def Vread(l,j,k):
    s=hs(j); d=W[f'ln1_w.{l}']; return np.linalg.svd(W[f'W_v.{l}'][s]*d)[2][:k].T
B=np.hstack([Vread(0,j,3) for j in [0,1,4,5]])
ub,sb,_=np.linalg.svd(B); Bb=ub[:,:3]
w=np.sum(Bb**2,1); o=np.argsort(-w)[:12]
print('B coord weights',list(o),np.round(w[o],2),'participation',round(1/np.sum((w/3)**2),1))
A=(W['W_q.0'][hs(2)]*lw).T@(W['W_k.0'][hs(2)]*lw)
u,s,vt=np.linalg.svd(A)
for i in range(0,24,2):
    ww=np.sum(u[:,i:i+2]**2,1)+np.sum(vt[i:i+2].T**2,1); o=np.argsort(-ww)[:6]
    print('0.2 QK sv',round(s[i],1),round(s[i+1],1),'top coords',list(o),np.round(ww[o]/4,2),'frac in B',round(float(np.linalg.norm(Bb.T@u[:,i:i+2])**2/2),2))
# ln1_w.0 on coordinates of 0.2's V-read
T=np.linalg.svd(W['W_v.0'][hs(2)]*lw)[2][:25].T
wt=np.sum(T**2,1); o=np.argsort(-wt)[:20]; print('T coords',list(o),np.round(wt[o],2))
print('ln1_w.0 at T top coords',np.round(lw[o],2))
```