```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs)
for kp in [12,16,22]:
    P=Vt[:kp].T
    M={j:P.T@g('W_q.0',j).T@g('W_k.0',j)@P for j in range(6)}
    X=M[1]@np.linalg.inv(M[5])
    ev=np.linalg.eigvals(X); idx=np.argsort(-abs(ev))
    print('kp',kp,'eig(M1 M5^-1):',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]))
    X2=np.linalg.inv(M[5])@M[1]
    ev=np.linalg.eigvals(X2); idx=np.argsort(-abs(ev))
    print('       eig(M5^-1 M1):',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]))
```