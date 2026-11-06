```python
import numpy as np
hd=64
g=W['ln1_w.0']
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
Pm=np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4),rd('W_k',0,2),rd('W_q',0,2)])
u,s,vt=np.linalg.svd(Pm,full_matrices=False)
print('pos-reader sv',' '.join(f'{x:.2f}' for x in s[:36]))
for kp in [16,24,32]:
    Ph=np.linalg.qr((vt[:kp]*g).T)[0]   # in h coords
    M=np.vstack([W['W_v.0'][j*hd:(j+1)*hd] for j in [1,2,3,5]])
    M2=M-(M@Ph)@Ph.T
    s2=np.linalg.svd(M2,compute_uv=False)
    print(kp,'V(1,2,3,5) minus P:',' '.join(f'{x:.2f}' for x in s2[20:36]))
```