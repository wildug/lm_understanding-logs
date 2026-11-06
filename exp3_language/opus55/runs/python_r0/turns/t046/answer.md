```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs)
print('QK stacked sv',np.round(S[:30],2))
for i in range(30):
    v=Vt[i]
    vv=[np.linalg.norm(g('W_v.0',j)@v) for j in range(6)]
    qk=[np.linalg.norm(g(nm,j)@v) for nm,j in [('W_q.0',1),('W_k.0',1),('W_q.0',5),('W_k.0',5)]]
    print(f'P{i:2d} sv {S[i]:.2f} qk',' '.join(f'{x:.2f}' for x in qk),'| V heads',' '.join(f'{x:.2f}' for x in vv))
lb=W['ln1_b.0']; lbn=lb/np.linalg.norm(lb)
print('b: V heads',' '.join(f'{np.linalg.norm(g("W_v.0",j)@lbn):.2f}' for j in range(6)))
D4=svd(W['W_o.0'][:,4*64:5*64]@g('W_v.0',4))[2][:4]
for i in range(4): print('D4',i,'V heads',' '.join(f'{np.linalg.norm(g("W_v.0",j)@D4[i]):.2f}' for j in range(6)))
```