```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Pc=np.eye(384)-P@P.T
OVh=lambda j: W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
for h in [1,5]:
    U,s,Vh=svd(OVh(h)@Pc)
    print(f'OV{h} (P removed):')
    for i in range(16,32):
        v=Vh[i]
        vv=[np.linalg.norm(g('W_v.0',j)@v) for j in range(6)]
        qk5=np.linalg.norm(g('W_q.0',5)@v)+np.linalg.norm(g('W_k.0',5)@v); qk1=np.linalg.norm(g('W_q.0',1)@v)+np.linalg.norm(g('W_k.0',1)@v)
        ov=[np.linalg.norm(OVh(j)@v) for j in range(6)]
        print(f'  {i:2d} sv {s[i]:.2f} | V heads',' '.join(f'{x:.2f}' for x in vv),f'| QK1 {qk1:.2f} QK5 {qk5:.2f} | OV heads',' '.join(f'{x:.2f}' for x in ov))
```