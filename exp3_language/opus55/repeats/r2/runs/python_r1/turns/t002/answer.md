```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
lines=[]
for l in range(4):
    for j in range(6):
        Q=rd('W_q',l,j); K=rd('W_k',l,j)
        M=Q.T@K
        ev=np.linalg.eigvals(K@Q.T); ev=ev[np.argsort(-np.abs(ev))]
        top=ev[:16]
        rot=np.sum(np.abs(top[np.abs(np.angle(top))>np.radians(20)]))/np.sum(np.abs(top))
        sv=np.linalg.svd(M,compute_uv=False)
        sym=np.linalg.norm((M+M.T)/2); asym=np.linalg.norm((M-M.T)/2)
        angs=' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[:8] if np.angle(e)>=-1e-9)
        lines.append(f'L{l}H{j} sv0 {sv[0]:.2f} sv5 {sv[5]:.2f} tr {np.trace(M):+.2f} sym/asym {sym/asym:.2f} rot {rot:.2f} | {angs}')
print('\n'.join(lines))
```