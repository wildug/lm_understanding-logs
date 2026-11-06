```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
_,_,Vt=np.linalg.svd(A); T=Vt[:27].T
PT=np.eye(384)-T@T.T
B=np.concatenate([W['W_q.0'][S(5)],W['W_k.0'][S(5)],W['W_q.0'][S(1)],W['W_k.0'][S(1)]],0)@PT
_,sb,Vb=np.linalg.svd(B); P=Vb[:40].T
w=W['ln1_w.0']; b=W['ln1_b.0']
for j in [4,0]:
    OV=W['W_o.0'][:,S(j)]@W['W_v.0'][S(j)]
    U,s,Vt2=np.linalg.svd(OV)
    print(f'L0H{j} unfolded OV sv', s[:6])
    for i in range(4):
        r=Vt2[i]; print(f'   read dir {i}: T {np.linalg.norm(T.T@r)**2:.2f}  P {np.linalg.norm(P.T@r)**2:.2f}  ln1_b proj {r@b/np.linalg.norm(b):+.2f}  w-weighted? corr(|r|,w)={np.corrcoef(np.abs(r),w)[0,1]:.2f}')
# also does H4 read the LN bias direction (constant)? compute OV applied to b (h = w*xhat + b)
for j in range(6):
    OV=W['W_o.0'][:,S(j)]@W['W_v.0'][S(j)]
    print(f'L0H{j} |OV b|={np.linalg.norm(OV@b):.3f}')
```