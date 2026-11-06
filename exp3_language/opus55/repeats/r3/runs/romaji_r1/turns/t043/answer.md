```python
import numpy as np
from scipy.linalg import eigh
w0=W['ln1_w.0']; w2=W['ln2_w.0']
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
QK=[W['W_q.0'][64*a:64*a+64]*w0 for a in range(6)]+[W['W_k.0'][64*a:64*a+64]*w0 for a in range(6)]
Vb=[W['W_v.0'][64*a:64*a+64]*w0 for a in [1,2,4,5]]
def G(M): return M.T@M/np.linalg.norm(M)**2*384
A=G(H3V)+G(H0V)
B=sum(G(m) for m in QK)/len(QK)+sum(G(m) for m in Vb)/4+0.3*np.eye(384)
lam,vec=eigh(A,B)
lam=lam[::-1]
print(np.round(lam[:40],2))
Fc=W['W_fc.0']*w2
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)/np.linalg.norm(v)
vec=vec[:,::-1]
print('Fc read', np.round([rd(Fc,vec[:,i]) for i in range(40)],1))
```