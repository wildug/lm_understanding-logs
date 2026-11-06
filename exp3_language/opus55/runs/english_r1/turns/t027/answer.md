```python
import numpy as np
l2=W['ln2_w.0']
FC=W['W_fc.0']*l2
u,s,vt=np.linalg.svd(FC)
lw0=W['ln1_w.0']
O2=W['W_o.0'][:,128:192]
Uo,So,_=np.linalg.svd(O2); O2sub=Uo[:,:30]
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,Vt=np.linalg.svd(OVu); U3=U[:,:3]
for k in range(6):
    v=vt[k]
    print(k,'sv',round(float(s[k]),2),'top coords',np.argsort(-np.abs(v))[:8],np.round(v[np.argsort(-np.abs(v))[:8]],2),
          '| in O2 sub',round(float(np.linalg.norm(O2sub.T@v)),2),'in U3',round(float(np.linalg.norm(U3.T@v)),2),
          'groupB energy',round(float((v[lw0<0.3]**2).sum()),2))
# how many neurons load on the top direction
load=u[:,0]*s[0]
print('neurons with |load|>2:',int((np.abs(load)>2).sum()),'sign split',int((load>2).sum()),int((load<-2).sum()))
```