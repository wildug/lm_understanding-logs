```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
_,_,Vt=np.linalg.svd(A); T=Vt[:27].T
for j in range(6):
    QK=W['W_q.0'][S(j)].T@W['W_k.0'][S(j)]
    M=T.T@QK@T
    ev=np.linalg.eigvals(M); idx=np.argsort(-np.abs(ev))
    sym=(M+M.T)/2; es=np.linalg.eigvalsh(sym)
    print(f'L0H{j} TT: trace/|M|*sqrt27={np.trace(M)/np.linalg.norm(M)/np.sqrt(27):+.2f} eigpos={ev.real.sum()/np.abs(ev).sum():+.2f} top eig', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx[:6]]), ' sym eig range', es[[0,1,2,-3,-2,-1]].round(2))
```