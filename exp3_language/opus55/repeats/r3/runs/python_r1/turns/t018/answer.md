```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T, S[:k]
hm={j:headmats(0,j) for j in range(6)}
B={j:hm[j][0].T@hm[j][1] for j in range(6)}
# P from combined q/k of heads 1 and 5, look at spectrum
stack=np.vstack([hm[1][0],hm[1][1],hm[5][0],hm[5][1]])
U,S,Vt=np.linalg.svd(stack,full_matrices=False); print('qk stack sv',S[:30].round(2))
for m in [8,10,12,14,16]:
    P=Vt[:m].T
    for j in [1,5]:
        Bp=P.T@B[j]@P
        Y=np.linalg.solve(Bp.T,Bp)
        ev=np.linalg.eigvals(Y)
        ang=np.degrees(np.angle(ev))/2
        order=np.argsort(-np.abs(ang))
        print(m,j,' '.join(f'{abs(ev[i]):.2f}<{ang[i]:.0f}' for i in order if ang[i]>=0))
```