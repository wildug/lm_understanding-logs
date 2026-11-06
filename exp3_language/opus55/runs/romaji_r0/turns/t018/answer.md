```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def orth(M,k=None):
    u,s,_=np.linalg.svd(M,full_matrices=False)
    if k is None: k=M.shape[1]
    return u[:,:k]
# input space of layer 0 (x-hat), use unfolded weights times ln weight (effective)
w0=W['ln1_w.0']
A=np.vstack([W['W_q.0']*w0,W['W_k.0']*w0,W['W_v.0']*w0])
_,sA,vA=np.linalg.svd(A,full_matrices=False)
Pin=vA[:100].T
for j in range(6):
    u,s,vt=np.linalg.svd(QKl(0,j)); _,so,vo=np.linalg.svd(OVl(0,j))
    print(f'L0H{j} q in Pin {np.linalg.norm(Pin.T@u[:,0])**2:.2f}, k in Pin {np.linalg.norm(Pin.T@vt[0])**2:.2f}, v1 {np.linalg.norm(Pin.T@vo[0])**2:.2f}')
# coordinate structure: are directions aligned with coordinates? check kurtosis of top directions
def kurt(v): v=v/np.linalg.norm(v); return (v**4).sum()*384
for j in range(6):
    u,s,vt=np.linalg.svd(QKl(0,j)); _,so,vo=np.linalg.svd(OVl(0,j))
    print(j,'kurtosis q %.1f k %.1f v1 %.1f v2 %.1f'%(kurt(u[:,0]),kurt(vt[0]),kurt(vo[0]),kurt(vo[1])), ' top coords k:',np.argsort(-np.abs(vt[0]))[:5], ' q:',np.argsort(-np.abs(u[:,0]))[:5], ' v1:',np.argsort(-np.abs(vo[0]))[:5])
print('gaussian kurtosis ~3')
print('ln1_w.0 at top coords', W['ln1_w.0'][np.argsort(-W['ln1_w.0'])[:10]], np.argsort(-W['ln1_w.0'])[:10])
```