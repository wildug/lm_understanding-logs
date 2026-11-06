```python
import numpy as np
hd=64
np.set_printoptions(linewidth=200, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
OV4=hm(0,4)[3]@hm(0,4)[2]; OV0=hm(0,0)[3]@hm(0,0)[2]
U4,S4,V4=np.linalg.svd(OV4); U0,S0,V0=np.linalg.svd(OV0)
print('S4',S4[:4],'S0',S0[:4])
print('out-dir overlap U4[:3] vs U0[:3]', np.linalg.svd(U4[:,:3].T@U0[:,:3],compute_uv=False))
print('in-dir overlap V4[:3] vs V0[:3]', np.linalg.svd(V4[:3]@V0[:3].T,compute_uv=False))
B=np.linalg.svd(np.concatenate([U4[:,:3],U0[:,:2]],1).T,full_matrices=False)[2][:4]  # 4-dim basis of outputs
for l in [1,2]:
    w1=W[f'ln1_w.{l}']; b1=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq,Wk,Wv,Wo=hm(l,j); QK=Wq.T@Wk/8
        A=B@QK@B.T
        qb=W[f'W_q.{l}'][s]@b1; c=B@(Wk.T@qb)/8
        print(f'L{l}H{j} A (x100):\n', A*100, '\n bias c:', c, ' |A|frac of QK %.2f'%(np.linalg.norm(A)/np.linalg.norm(QK)))
```