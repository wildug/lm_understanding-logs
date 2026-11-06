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
taus={}
for j in [0,2,3]:
    M=g('W_q.0',j).T@g('W_k.0',j); taus[j]=svd(P.T@M@T)[2][0]
# also directions from later-head prev preferences
rng=np.random.default_rng(0)
n5=np.linalg.norm(A5,axis=1); sel=n5>1.5; a=A5[sel]/n5[sel,None]
n1=np.linalg.norm(A1,axis=1); sel1=n1>1.5; c=A1[sel1]/n1[sel1,None]
def stats(v,X):
    v=v/np.linalg.norm(v); p=X@v
    return np.mean(np.abs(p)>0.5), np.mean(p**2)
null=[stats(rng.normal(size=27),a) for _ in range(200)]
nullm=np.mean([x[1] for x in null]); nulls=np.std([x[1] for x in null]); nullf=np.mean([x[0] for x in null])
print('A5 null mean-sq-proj %.3f sd %.3f  frac|p|>0.5 %.3f'%(nullm,nulls,nullf))
for j in taus:
    f,m=stats(taus[j],a); f1,m1=stats(taus[j],c)
    print(f'tau{j}: A5 meansq {m:.3f} (z {(m-nullm)/nulls:.1f}) frac>0.5 {f:.3f} | A1 meansq {m1:.3f} frac>0.5 {f1:.3f}')
# top principal directions of A5 for comparison
ev,evec=np.linalg.eigh(a.T@a); print('A5 top eig frac',np.round(ev[::-1][:5]/ev.sum(),3))
for j in taus: print(f'tau{j} cos with A5 top PCs',np.round(np.abs(evec[:,::-1][:,:5].T@taus[j]),2))
```