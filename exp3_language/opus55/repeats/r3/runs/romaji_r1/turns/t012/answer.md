```python
import numpy as np
for l in range(4):
    w=W[f'ln1_w.{l}']
    row=[]
    for h in range(6):
        s=slice(64*h,64*h+64)
        V=W[f'W_v.{l}'][s]*w; O=W[f'W_o.{l}'][:,s]
        ev=np.linalg.eigvals(V@O)
        row.append('H%d copy=%.2f top=%s'%(h, ev.real.sum()/np.abs(ev).sum(), ','.join(f'{abs(x):.1f}@{np.degrees(np.angle(x)):.0f}' for x in ev[np.argsort(-np.abs(ev))[:4]])))
    print('L%d'%l); print('\n'.join(row))
```