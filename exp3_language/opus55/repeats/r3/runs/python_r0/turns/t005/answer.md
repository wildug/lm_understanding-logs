```python
import numpy as np
hd=64
def lnw(l): return W[f'ln1_w.{l}'], W[f'ln1_b.{l}']
U=[]
for l in [1,2,3]:
    w1,b1=lnw(l)
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        qb=W[f'W_q.{l}'][s]@b1
        u=w1*(W[f'W_k.{l}'][s].T@qb)/8   # residual-direction (pre-LN) for key logit
        U.append(u)
U=np.array(U)
Un=U/np.linalg.norm(U,axis=1,keepdims=True)
np.set_printoptions(linewidth=200)
print(np.round(Un@Un.T,2))
# how layer0 heads/mlp write into these directions
w10,b10=lnw(0)
for i,u in enumerate(U[:6]):
    r=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*w10)
        r.append(np.linalg.norm(u@OV))
        # bias of value: W_o W_v b
    r.append(np.linalg.norm(u@W['W_proj.0']))
    vb=[float(u@W['W_o.0'][:,j*hd:(j+1)*hd]@(W['W_v.0'][j*hd:(j+1)*hd]@b10)) for j in range(6)]
    print('L1H%d'%i, np.round(r,2), 'vbias', np.round(vb,2))
```