```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
Wq,Wk,Wv,Wo=head(3,3)
def eigprof(src):
    _,_,Wv1,Wo1=head(*src)
    e=np.linalg.eigvals((Wk@Wo1)@(Wv1@Wq.T))
    return np.sort(e.real)[::-1], np.abs(e.imag)
print("eig real parts of QK(L3H3) @ OV(source): top20 / entries 20-45 / min")
for src in [(0,3),(0,0),(0,1),(0,5),(1,0),(1,3),(2,0),(2,2)]:
    r,im=eigprof(src)
    print(src,"top",r[:8],"| 20..32",r[20:32],"| min",r[-3:])
# magnitude-sorted eigenvalues for L0H3 source
_,_,Wv1,Wo1=head(0,3)
e=np.linalg.eigvals((Wk@Wo1)@(Wv1@Wq.T))
m=np.sort(np.abs(e))[::-1]
print("abs eig sorted (L0H3 source):",m[:40])
# Also same analysis for an alternative 'T-free' token-diagonal test: L0H3 OV with its own QK (direct)? skip
# Q-side token reading profile: singular values of Wq(L3H3) restricted to induction eigvecs? Instead: eigen decomposition of symmetric part
N=Wq.T@Wk@Wo1@Wv1
S=(N+N.T)/2
ws=np.linalg.eigvalsh(S)
print("symmetric part eigs top 30:",np.sort(ws)[::-1][:30])
print("symmetric part eigs bottom 10:",np.sort(ws)[:10])
```