```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
QK3=QKl(0,3); QK0=QKl(0,0)
ev,V=np.linalg.eig(QK3)
idx=np.argsort(-np.abs(ev))
print('L0H3 eig:',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx][:60]))
ev0=np.linalg.eigvals(QK0); i0=np.argsort(-np.abs(ev0))
print('L0H0 eig:',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev0[i0][:40]))
# planes of L0H3 eigenpairs; restrict QK0 and QK3 to each plane
done=set()
for t in idx[:40]:
    e=ev[t]
    if e.imag<=1e-6: continue
    v=V[:,t]; Pl=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
    M3=Pl.T@QK3@Pl; M0=Pl.T@QK0@Pl
    def rot(M):
        a=(M[0,0]+M[1,1])/2; b=(M[1,0]-M[0,1])/2
        return np.degrees(np.arctan2(b,a)), np.hypot(a,b), np.linalg.norm(M)
    r3=rot(M3); r0=rot(M0)
    print(f'plane eig {abs(e):.2f}@{np.degrees(np.angle(e)):.0f}: L0H3 rot-part angle {r3[0]:.0f} mag {r3[1]:.2f} (|M| {r3[2]:.2f}) | L0H0 angle {r0[0]:.0f} mag {r0[1]:.2f} (|M| {r0[2]:.2f})')
```