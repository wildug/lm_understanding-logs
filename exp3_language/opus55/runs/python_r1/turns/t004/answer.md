```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j)
    print(f'L0H{j} Wv sv',np.round(np.linalg.svd(Wv,compute_uv=False),2))
    print(f'L0H{j} OV sv',np.round(np.linalg.svd(Wo@Wv,compute_uv=False)[:64],2))
# raw Wv (without ln weight) for comparison
for j in [1,5]:
    s=slice(64*j,64*j+64)
    print(f'raw W_v.0 H{j} sv',np.round(np.linalg.svd(W['W_v.0'][s],compute_uv=False),2))
# which downstream readers read the output subspaces of L0 heads
def outsub(l,j,k):
    Wq,Wk,Wv,Wo=hd(l,j); u,s,vt=np.linalg.svd(Wo@Wv); return u[:,:k]
readers={}
readers['fc0']=W['W_fc.0']*W['ln2_w.0']
for l in range(1,4):
    w=W[f'ln1_w.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        readers[f'q{l}{j}']=W[f'W_q.{l}'][s]*w; readers[f'k{l}{j}']=W[f'W_k.{l}'][s]*w; readers[f'v{l}{j}']=W[f'W_v.{l}'][s]*w
    readers[f'fc{l}']=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
for j in range(6):
    k=24 if j in (1,2,5) else 2
    O=outsub(0,j,k)
    rr={n:(fn(R@O)**2)/(fn(R)**2)/(k/384) for n,R in readers.items()}
    print(f'L0H{j} out(k={k}) read-ratio:',' '.join(f'{n}:{v:.1f}' for n,v in rr.items() if (v>2.0 or n.startswith('fc'))))
```