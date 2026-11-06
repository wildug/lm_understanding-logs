```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
# all in h-space now (raw weights act on h)
lb=W['ln1_b.0']
dirs={}
for j in range(6):
    Q=g('W_q.0',j);K=g('W_k.0',j);V=g('W_v.0',j);O=W['W_o.0'][:,j*64:(j+1)*64]
    M=Q.T@K
    PT=P.T@M@T; u,s,vt=svd(PT)
    TT=T.T@M@T; u2,s2,vt2=svd(TT)
    kbias=T.T@(K.T@(Q@lb))
    OVT=O@V@T; u3,s3,vt3=svd(OVT)
    print(f'L0H{j} PT sv',np.round(s[:5],2),' TT sv',np.round(s2[:5],2),' keybias-in-T %.2f'%np.linalg.norm(kbias),' OV on T sv',np.round(s3[:5],2))
    dirs[j]=(vt[0],vt2[0],u2[:,0],vt3[0])
names=['PTkey','TTkey','TTq','OVin']
print('cosines between leading token directions:')
keys=[(j,n) for j in [0,2,3,4] for n in range(4)]
for a in keys:
    print(f'H{a[0]}{names[a[1]]:6s}',' '.join(f'{abs(dirs[a[0]][a[1]]@dirs[b[0]][b[1]]):.2f}' for b in keys))
```