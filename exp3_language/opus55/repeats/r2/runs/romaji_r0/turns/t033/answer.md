```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
mass=[21,99,58,39,184,383]
P=np.eye(384)
for d in mass: P[d,d]=0
OV03=hp(0,3)[3]@hp(0,3)[2]
Ms={}
for (l,j) in [(3,3),(2,4),(1,2),(1,1),(2,0),(3,0),(3,5),(2,1)]:
    Wq,Wk,_,_=hp(l,j); Ms[(l,j)]=(Wq.T@Wk/8)@P@OV03
# input side of OV03 token space
_,s,vt=np.linalg.svd(hp(0,3)[2]); 
for k in [20,24,28]:
    Tk=vt[:k].T
    # q-side subspace from L3H3 M
    U,S,_=np.linalg.svd(Ms[(3,3)]@Tk); Tq=U[:,:k]
    N={key:Tq.T@M@Tk for key,M in Ms.items()}
    print('k',k,'N33 sv',np.linalg.svd(N[(3,3)],compute_uv=False).round(3))
    for key in N:
        if key==(3,3): continue
        ev=np.linalg.eigvals(np.linalg.solve(N[(3,3)],N[key]))
        nreal=np.sum(np.abs(ev.imag)<0.02*np.abs(ev).max())
        print('   ',key,'real eig count',nreal,'/',k, np.sort(ev.real)[::-1][:8].round(2))
```