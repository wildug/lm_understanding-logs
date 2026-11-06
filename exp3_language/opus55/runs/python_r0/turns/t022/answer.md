```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
Wf=W['W_fc.0']*W['ln2_w.0']
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
A5=Wf@OVh(5)@T; A1=Wf@OVh(1)@T
n5=np.linalg.norm(A5,axis=1); n1=np.linalg.norm(A1,axis=1)
print('hist n5',np.histogram(n5,bins=[0,0.5,1,1.5,2,3,4,6,10])[0])
print('hist n1',np.histogram(n1,bins=[0,0.5,1,1.5,2,3,4,6,10])[0])
print('corr n5 n1',np.corrcoef(n5,n1)[0,1], ' both>1.5:',((n5>1.5)&(n1>1.5)).sum(),' n5>1.5:',(n5>1.5).sum(),' n1>1.5:',(n1>1.5).sum())
# also full neuron input norm vs these
nf=np.linalg.norm(Wf,axis=1); print('Wf row norm quantiles',np.round(np.quantile(nf,[0.1,0.5,0.9]),2))
big=n5>1.5
An=A5[big]/n5[big,None]
C=An@An.T; np.fill_diagonal(C,0)
print('strong A5 neurons',big.sum(),'max-cos quantiles',np.round(np.quantile(C.max(1),[0.1,0.5,0.9]),2),'baseline',round(float(np.sqrt(2*np.log(big.sum())/27)),2))
from sklearn.cluster import KMeans
for k in [20,28,40]:
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(An)
    cs=[];sz=[]
    for c in range(k):
        m=An[km.labels_==c]; cen=m.mean(0); cs.append(np.linalg.norm(cen)); sz.append(len(m))
    print(k,'cluster mean-resultant lengths',np.round(sorted(cs,reverse=True),2)[:k], 'sizes',sorted(sz,reverse=True))
```