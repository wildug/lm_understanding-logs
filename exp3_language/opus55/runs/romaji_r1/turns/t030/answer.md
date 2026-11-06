```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def ov(l,j):
    g=W[f'ln1_w.{l}']
    return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@(W[f'W_v.{l}'][j*hd:(j+1)*hd]*g)
O=ov(3,3)
for rU,rO in [(28,28),(32,40),(40,40),(26,50)]:
    c=np.linalg.svd(colsp(W['W_proj.3'],rU).T@colsp(O,rO),compute_uv=False)
    print(f"proj3 {rU} vs L3H3 out {rO}:",c[:32])
# Also L3H3 OV input side vs MLP3 input side? and L3H3 OV rank structure
print("L3H3 OV sv:",np.linalg.svd(O,compute_uv=False)[:40])
# Induction head out projected onto proj3's top-25 space: sv
U=colsp(W['W_proj.3'],25)
print("L3H3 OV restricted to proj3-25 sv:",np.linalg.svd(U.T@O,compute_uv=False))
```