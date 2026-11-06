```python
import numpy as np
lw0=W['ln1_w.0']
Q2=W['W_q.0'][128:192]*lw0; K2=W['W_k.0'][128:192]*lw0
u,s,vt=np.linalg.svd(np.concatenate([Q2,K2])); P=vt[:24].T
M=P.T@(Q2.T@K2)@P
ev,evec=np.linalg.eig(M)
order=np.argsort(-np.abs(ev)); ev=ev[order]; evec=evec[:,order]
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,Vt=np.linalg.svd(OVu)
inp=Vt[:3]  # input directions read by uniform heads
for k in range(len(ev)):
    v=P@evec[:,k]; v=v/np.linalg.norm(v)
    ov=[abs(np.vdot(v,inp[t])) for t in range(3)]
    print(f'eig {abs(ev[k]):.2f}@{np.degrees(np.angle(ev[k])):.0f}  overlap with uniform-input dirs',np.round(ov,2))
# L0H3 rank-1 direction overlap
Q3=W['W_q.0'][192:256]*lw0; K3=W['W_k.0'][192:256]*lw0
uu,ss,vv=np.linalg.svd(Q3.T@K3); print('L0H3 top sv',np.round(ss[:3],2),'q-dir overlap with uniform in',np.round(np.abs(inp@uu[:,0]),2),'k-dir',np.round(np.abs(inp@vv[0]),2))
```