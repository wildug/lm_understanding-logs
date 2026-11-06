```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
rn3=np.linalg.norm(W['W_proj.3'],axis=1)
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
for nm,sc in [('proj3rows',rn3),('lnbias',score)]:
    for ns in [10,20,40]:
        S=np.argsort(-sc)[:ns]
        print(nm,ns,'energy of raw dirs on special coords:', np.array([np.sum(Uo[S,i]**2) for i in [0,1,5,10,20,22,23,24,25,26,27,28,29]]).round(2))
# after removing 40 proj3-row coords: extras and their overlap with raw extras / raw token dirs
S=np.argsort(-rn3)[:40]; keep=np.setdiff1d(np.arange(384),S)
A=W['W_proj.3'][keep]; Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
raw_tok=Uo[keep][:,1:24]; raw_ex=Uo[keep][:,24:28]; raw_bulk=Uo[keep][:,28:40]
for i in range(20,28):
    u=Ua[:,i]
    print(i,Sa[i].round(1),'overlap raw tok %.2f raw extras %.2f raw bulk28-40 %.2f raw top0 %.2f'%(np.linalg.norm(raw_tok.T@u)**2,np.linalg.norm(raw_ex.T@u)**2,np.linalg.norm(raw_bulk.T@u)**2,(Uo[keep,0]@u)**2))
```