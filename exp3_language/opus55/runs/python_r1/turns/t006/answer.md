```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
_,_,vt=np.linalg.svd(hd(0,4)[2]); P=vt[:2].T
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
print('P coords: top |entries| P0',np.round(np.sort(abs(P[:,0]))[-6:],2),'P1',np.round(np.sort(abs(P[:,1]))[-6:],2))
w0=W['ln1_w.0']; idx=np.argsort(-w0)[:30]; print('top ln1_w.0 coords',idx[:30], np.round(w0[idx],2))
print('P mass on top-30 ln coords',np.round((P[idx]**2).sum(0),2),' T mass per dim on top-30',(T[idx]**2).sum()/27)
# extra QK modes of positional heads
PT=np.linalg.qr(np.hstack([P,T]))[0]
Pc=np.eye(384)-PT@PT.T
for j in [1,5,2,3]:
    Wq,Wk,Wv,Wo=hd(0,j); QK=Pc@(Wq.T@Wk)@Pc
    U,S,Vt=np.linalg.svd(QK); print(f'L0H{j} QK outside P,T: sv',np.round(S[:10],2))
    ev=np.linalg.eigvals((Wk@Pc)@(Pc@Wq.T)); ev=ev[np.argsort(-abs(ev))]
    print('   eig',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[:12]))
# shared subspace among Q/K of L0 heads outside P and T
mats=[]
for j in [1,5,2,3,0]:
    Wq,Wk,Wv,Wo=hd(0,j)
    mats+= [Wq@Pc, Wk@Pc]
S=np.linalg.svd(np.vstack(mats),compute_uv=False); print('stacked QK readers outside P,T sv',np.round(S[:30],2))
# compare with stacked V readers outside P
matsv=[hd(0,j)[2] for j in [1,5,2]]
print('stacked V(1,5,2) sv',np.round(np.linalg.svd(np.vstack(matsv),compute_uv=False)[:40],2))
```