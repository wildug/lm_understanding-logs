```python
import numpy as np
hd=64
for js in [[1],[5],[1,5],[1,5,2]]:
    M=np.vstack([W['W_v.0'][j*hd:(j+1)*hd] for j in js])
    s=np.linalg.svd(M,compute_uv=False)
    print(js,' '.join(f'{x:.2f}' for x in s[18:40]))
M=np.vstack([W['W_v.0'][j*hd:(j+1)*hd] for j in [1,5]])
u,s,vt=np.linalg.svd(M,full_matrices=False)
g=W['ln1_w.0']
# positional overlap of each right singular vector (in h coords -> xhat coords multiply by g)
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
P=np.linalg.svd(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),full_matrices=False)[2][:20]
Ph=np.linalg.qr((P*g).T)[0]
print('Pfrac per V-dir',' '.join(f'{np.linalg.norm(Ph.T@vt[i])**2:.2f}' for i in range(34)))
```