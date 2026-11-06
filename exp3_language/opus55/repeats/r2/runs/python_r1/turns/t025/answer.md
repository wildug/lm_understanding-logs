```python
import numpy as np
hd=64
g=W['ln1_w.0']
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
Pm=np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4),rd('W_k',0,2),rd('W_q',0,2)])
vt=np.linalg.svd(Pm,full_matrices=False)[2]
Ph=np.linalg.qr((vt[:24]*g).T)[0]
for js in [[1,2,3,5],[0,1,2,3,4,5]]:
    M=np.vstack([W['W_v.0'][j*hd:(j+1)*hd] for j in js])
    M2=M-(M@Ph)@Ph.T
    print(js,'V',' '.join(f'{x:.2f}' for x in np.linalg.svd(M2,compute_uv=False)[:32]))
for m in ['q','k']:
    M=W[f'W_{m}.0']; M2=M-(M@Ph)@Ph.T
    print(m,' '.join(f'{x:.2f}' for x in np.linalg.svd(M2,compute_uv=False)[:32]))
M=W['W_fc.0']; M2=M-(M@Ph)@Ph.T
print('fc0',' '.join(f'{x:.2f}' for x in np.linalg.svd(M2,compute_uv=False)[:40]))
```