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
sel=(n5>1.5)&(n1>1.5)
a=A5[sel]/n5[sel,None]; c=A1[sel]/n1[sel,None]
cs=(a*c).sum(1)
print('neurons with both strong:',sel.sum())
print('cos(prev functional, 2back functional) histogram:',np.histogram(cs,bins=[-1,-0.8,-0.6,-0.4,-0.2,0,0.2,0.4,0.6,0.8,1])[0])
# null: random pairing
rng=np.random.default_rng(0)
csn=(a*c[rng.permutation(len(c))]).sum(1)
print('null (shuffled pairing) histogram       :',np.histogram(csn,bins=[-1,-0.8,-0.6,-0.4,-0.2,0,0.2,0.4,0.6,0.8,1])[0])
# among highly aligned neurons, do they share one direction?
hi=np.abs(cs)>0.6
d=(a[hi]+np.sign(cs[hi])[:,None]*c[hi]); d=d/np.linalg.norm(d,axis=1,keepdims=True)
C=np.abs(d@d.T)
print('aligned neurons',hi.sum(),' mean pairwise |cos| among their directions %.2f'%((C.sum()-len(d))/(len(d)*(len(d)-1))))
ev=np.linalg.eigvalsh(d.T@d)[::-1]; print('second-moment eig of aligned directions',np.round(ev[:8],1))
```