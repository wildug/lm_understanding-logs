```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
U,s,Vt=np.linalg.svd(A)
QK5=np.concatenate([W['W_q.0'][S(5)],W['W_k.0'][S(5)]],0)
Uq,sq,Vq=np.linalg.svd(QK5)
print('H5 qk stacked sv', sq[:50].round(2))
for kpos in [10,20,30,40]:
    P=Vq[:kpos].T
    fr=[np.linalg.norm(P.T@Vt[i])**2 for i in range(36)]
    print(f'pos top{kpos} energy of V-dir i:', np.round(fr,2))
# H4 plane
w=W['ln1_w.0']
OV4=W['W_o.0'][:,S(4)]@(W['W_v.0'][S(4)]*w)
V4=np.linalg.svd(OV4)[2][:2].T
print('H4 plane energy per Vdir', np.round([np.linalg.norm(V4.T@Vt[i])**2 for i in range(36)],2))
```