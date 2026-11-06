```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w=W['ln1_w.0']
Wq=W['W_q.0']*w; Wk=W['W_k.0']*w; Wv=W['W_v.0']*w; Wo=W['W_o.0']
S=lambda j: slice(64*j,64*j+64)
for j in range(6):
    QK=Wq[S(j)].T@Wk[S(j)]
    ev=np.linalg.eigvals(QK); idx=np.argsort(-np.abs(ev))[:12]
    print(f'L0H{j}', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]))
# projector onto H4 read 2D
OV4=Wo[:,S(4)]@Wv[S(4)]
U,s,Vt=np.linalg.svd(OV4); V2=Vt[:3].T
P=V2@V2.T
for j in range(6):
    QK=Wq[S(j)].T@Wk[S(j)]
    print(f'L0H{j} frac QK in H4read3D (both sides): {np.linalg.norm(P@QK@P)/np.linalg.norm(QK):.2f}; q-side only {np.linalg.norm(P@QK)/np.linalg.norm(QK):.2f}; k-side only {np.linalg.norm(QK@P)/np.linalg.norm(QK):.2f}')
    print('   restricted 3x3:', (V2.T@QK@V2).round(2).tolist())
```