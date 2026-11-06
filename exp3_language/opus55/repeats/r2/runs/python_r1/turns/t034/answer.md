```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
srcs={f'L{l}H{j}':outsp(ov(l,j),16) for l in range(3) for j in range(6)}
srcs['M0']=outsp(W['W_proj.0'],32); srcs['M1']=outsp(W['W_proj.1'],32); srcs['M2']=outsp(W['W_proj.2'],32)
def frac(M,B):
    u,s,vt=np.linalg.svd(M,full_matrices=False); top=vt[:12]*s[:12,None]
    return np.linalg.norm(top@B)**2/(top**2).sum()
for (l,j) in [(3,5),(3,1),(3,0),(2,1)]:
    for m in 'qk':
        M=rd(f'W_{m}',l,j)
        sc=sorted(((frac(M,B)/(B.shape[1]/384),k) for k,B in srcs.items()),reverse=True)[:6]
        print(f'L{l}H{j} {m}:',' '.join(f'{k}x{v:.1f}' for v,k in sc))
    A=rd('W_q',l,j).T@rd('W_k',l,j); e=np.sort(np.linalg.eigvals(A).real)[::-1]
    print('   QK eig real top',' '.join(f'{x:.2f}' for x in e[:12]))
```