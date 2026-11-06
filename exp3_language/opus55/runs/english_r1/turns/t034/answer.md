```python
import numpy as np
lw0=W['ln1_w.0']; B=lw0<0.3
for j in [2,3,0,5]:
    V=W['W_v.0'][64*j:64*j+64]*lw0; O=W['W_o.0'][:,64*j:64*j+64]
    u,s,vt=np.linalg.svd(O@V)
    print('L0H%d'%j,'OV top input dirs: group-B energy',[round(float((vt[k][B]**2).sum()),2) for k in range(6)], 'sv',np.round(s[:6],2))
FC=W['W_fc.0']*W['ln2_w.0']
_,_,vfc=np.linalg.svd(FC)
V3=W['W_v.0'][192:256]*lw0; O3=W['W_o.0'][:,192:256]
u3,s3,vt3=np.linalg.svd(O3@V3)
print('L0H3 top input dirs vs MLP0 top dirs |cos|:'); print(np.round(np.abs(vt3[:5]@vfc[:5].T),2))
# where does L0H3 write: overlap with U3 (sink) and with L0H2 output
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,_=np.linalg.svd(OVu); U3=U[:,:3]
print('L0H3 top output dirs in sink U3:',[round(float(np.linalg.norm(U3.T@u3[:,k])),2) for k in range(5)])
```