```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
lb=W['ln1_b.0']
D4=svd(W['W_o.0'][:,4*64:5*64]@g('W_v.0',4))[2][:4].T
D0=svd(W['W_o.0'][:,0:64]@g('W_v.0',0))[2][:2].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
for name,extra in [('P',None),('P+b',[lb[:,None]]),('P+b+H4in2',[lb[:,None],D4[:,:2]]),('P+b+H4in4',[lb[:,None],D4]),('P+b+H4in4+H0in2',[lb[:,None],D4,D0])]:
    B=P if extra is None else np.linalg.qr(np.hstack([P]+extra))[0]
    Pc=np.eye(384)-B@B.T
    s=np.linalg.svd(Vs@Pc,compute_uv=False)
    s1=np.linalg.svd(g('W_v.0',1)@Pc,compute_uv=False); s5=np.linalg.svd(g('W_v.0',5)@Pc,compute_uv=False)
    print(name,B.shape[1],'V15:',np.round(s[:30],2)); print('     V1:',np.round(s1[:30],2)); print('     V5:',np.round(s5[:30],2))
```