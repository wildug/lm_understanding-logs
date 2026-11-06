```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
w0=W['ln1_w.0']
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
cols=[]
for j,k in [(5,20),(1,10)]:
    Wq,Wk,_,_=hd(0,j); U,S,Vt=np.linalg.svd(Wq.T@Wk); cols+= [U[:,:k],Vt[:k].T]
_,_,vt=np.linalg.svd(hd(0,4)[2]); cols.append(vt[:3].T)
Z=np.linalg.svd(np.hstack(cols),full_matrices=False)[0][:,:24]
outs=[]
for j in range(6):
    _,_,Wv,Wo=hd(0,j); u,s,vt=np.linalg.svd(Wo@Wv); outs.append(u[:,:(24 if j in (1,2,5) else 3)])
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0][:,:80]
Pz=np.eye(384)-Z@Z.T
Pzo=np.eye(384)-np.linalg.qr(np.hstack([Z,O]))[0]@np.linalg.qr(np.hstack([Z,O]))[0].T
def sub(M,P,k=34):
    _,_,vt=np.linalg.svd(M@P); return vt[:k].T
R={'V1':sub(hd(0,1)[2],Pz),'V5':sub(hd(0,5)[2],Pz),'V2':sub(hd(0,2)[2],Pz),
   'Qall':sub(W['W_q.0']*w0,Pz),'Kall':sub(W['W_k.0']*w0,Pz),'fc0':sub(W['W_fc.0']*W['ln2_w.0'],Pzo)}
names=list(R)
rng=np.random.default_rng(0)
A=np.linalg.qr(rng.normal(size=(384,34)))[0];B=np.linalg.qr(rng.normal(size=(384,34)))[0]
print('random 34 vs 34 top cosines',np.round(np.linalg.svd(A.T@B,compute_uv=False)[:5],2))
for i in range(len(names)):
    for j in range(i+1,len(names)):
        c=np.linalg.svd(R[names[i]].T@R[names[j]],compute_uv=False)
        print(f'{names[i]:>4} vs {names[j]:>4}: #cos>0.7={int((c>0.7).sum())} >0.5={int((c>0.5).sum())} >0.4={int((c>0.4).sum())}  cos[20:32]',np.round(c[20:32],2))
```