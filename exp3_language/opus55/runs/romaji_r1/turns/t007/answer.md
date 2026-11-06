```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
g=W['ln1_w.0']
for l in [0,1]:
  g=W[f'ln1_w.{l}']
  for j in range(6):
    s=slice(j*hd,(j+1)*hd)
    Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g
    M=Wk@Wq.T/8
    ev=np.linalg.eigvals(M)
    o=np.argsort(-np.abs(ev))[:16]
    print(f"L{l}H{j} top eig |.|:",np.abs(ev[o]).round(3))
    print("      phase(deg):",np.degrees(np.angle(ev[o])).round(0))
    # symmetric part eigen
    QK=Wq.T@Wk/8; Sy=(QK+QK.T)/2; es=np.linalg.eigvalsh(Sy)
    print("      sym part top +:",es[::-1][:6].round(3)," top -:",es[:6].round(3))
```