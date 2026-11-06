```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
M=QKl(3,3)@OVl(0,3)
ev=np.linalg.eigvals(M); idx=np.argsort(-np.abs(ev))
print('L3H3 o L0H3 eig (abs, angle):'); print(' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx][:50]))
M2=QKl(3,4)@OVl(0,3)
ev=np.linalg.eigvals(M2); idx=np.argsort(-np.abs(ev))
print('L3H4 o L0H3:'); print(' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx][:40]))
M3=QKl(3,3)@OVl(0,0)
ev=np.linalg.eigvals(M3); idx=np.argsort(-np.abs(ev))
print('L3H3 o L0H0:'); print(' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx][:30]))
M4=QKl(3,3)
ev=np.linalg.eigvals(M4); idx=np.argsort(-np.abs(ev))
print('L3H3 QK itself:'); print(' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx][:40]))
print('sv OV L0H3', np.linalg.svd(OVl(0,3),compute_uv=False)[:45])
```