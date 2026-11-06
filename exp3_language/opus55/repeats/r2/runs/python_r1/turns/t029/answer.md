```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
O0=outsp(ov(0,0),2); O4=outsp(ov(0,4),2)
print('o0 vs o4 output cos',np.round(np.linalg.svd(O0.T@O4,compute_uv=False),2))
print('o0 sv',np.round(np.linalg.svd(ov(0,0),compute_uv=False)[:3],2),'o4 sv',np.round(np.linalg.svd(ov(0,4),compute_uv=False)[:3],2))
# orthogonalize o0 against o4
O0p=np.linalg.qr(O0-O4@(O4.T@O0))[0]
for l in [1,2]:
    for j in range(6):
        A=rd('W_q',l,j).T@rd('W_k',l,j); n=np.linalg.norm(A)
        r=[]
        for a,X in [('o0',O0p),('o4',O4)]:
            for c,Y in [('o0',O0p),('o4',O4)]:
                B=X.T@A@Y; r.append(f'{a}>{c} tr{np.trace(B):+.2f} n{np.linalg.norm(B):.2f}')
        print(f'L{l}H{j} '+' | '.join(r))
```