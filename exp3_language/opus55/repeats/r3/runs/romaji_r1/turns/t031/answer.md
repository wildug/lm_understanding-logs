```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.05])
C=np.linalg.qr(np.hstack(cols))[0]
Fr=Fc-Fc@C@C.T
u,s,vt=np.linalg.svd(Fr,full_matrices=False)
# H3 V learned row space: rows of V3 (acting on n). take top 40 right singular vectors
V3=W['W_v.0'][192:256]*w0
sv3=np.linalg.svd(V3,compute_uv=False)
R3=np.linalg.svd(V3)[2][:40].T
# union of all L0 V/Q/K learned row spaces (input space of layer0 = tok+pos)
A=np.vstack([W[f'W_{m}.0']*w0 for m in 'qkv'])
ua,sa_,va=np.linalg.svd(A)
R0=va[:120].T
for i in range(34):
    print(i+1, '%.2f'%s[i], ' in H3V40: %.2f'%np.linalg.norm(R3.T@vt[i])**2, ' in L0 QKV top120: %.2f'%np.linalg.norm(R0.T@vt[i])**2)
```