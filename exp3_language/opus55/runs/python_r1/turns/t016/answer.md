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
Pz=np.eye(384)-Z@Z.T
_,s1,vt1=np.linalg.svd(hd(0,1)[2]@Pz); T=vt1[:27].T  # token basis ordered by H1 importance
print('H1 V sv (token basis order)',np.round(s1[:27],2))
F=W['W_fc.0']*W['ln2_w.0']
print('fc0 energy per T basis dir (rel):',np.round(fn(F@T,axis=0)**2/ (fn(F@T)**2/27),2))
# key-side token preferences of each L0 head: project QK^T q-side bias + top modes onto T
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j); QK=Wq.T@Wk
    U,S,Vt=np.linalg.svd(QK)
    kt=[T.T@Vt[i] for i in range(3)]
    b=W['ln1_b.0']; keyonly=Wk.T@(W['W_q.0'][64*j:64*j+64]@b)
    print(f'L0H{j}: key-only T-proj norm {fn(T.T@keyonly):.3f}/{fn(keyonly):.3f}; top QK key-vecs T-mass',[round(float(fn(x)**2),2) for x in kt],
          ' their dominant T-index',[int(np.argmax(abs(x))) for x in kt], ' max-share',[round(float(np.max(x**2)/max(fn(x)**2,1e-9)),2) for x in kt])
# L0H0: key-side token vector (weighted by query P-direction)
Wq,Wk,Wv,Wo=hd(0,0)
_,_,vt=np.linalg.svd(hd(0,4)[2]); P=vt[:2].T
for i in range(2):
    kv=Wk.T@(Wq@P[:,i])   # key-side vector when query has P-direction i
    print(f' L0H0 key token-vector for query P{i}: T-coords',np.round(T.T@kv,2))
```