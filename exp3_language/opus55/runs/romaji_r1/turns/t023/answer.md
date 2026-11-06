```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def raw(name,l,j): return W[f'{name}.{l}'][j*hd:(j+1)*hd]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
g=W['ln1_w.0']
V3=raw('W_v',0,3); V0=raw('W_v',0,0)
Q3=raw('W_q',0,3)*g; K3=raw('W_k',0,3)*g
P=rowsp(np.vstack([Q3,K3]),24)
for nm,M in [('V3raw',V3),('V0raw',V0),('V3g',V3*g),('V0g',V0*g)]:
    Mp=M-(M@P)@P.T
    print(nm,"sv:",np.linalg.svd(M,compute_uv=False)[:36])
    print(nm,"sv after removing P:",np.linalg.svd(Mp,compute_uv=False)[:36])
# random init reference: 64x384 N(0,0.02)
rng=np.random.default_rng(0)
print("random init sv:",np.linalg.svd(rng.normal(0,0.02,(64,384)),compute_uv=False)[[0,10,30,63]])
# Combined
M=np.vstack([V3,V0]); print("V3+V0 raw sv:",np.linalg.svd(M,compute_uv=False)[:40])
```