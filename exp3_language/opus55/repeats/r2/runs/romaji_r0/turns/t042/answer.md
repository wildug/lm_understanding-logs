```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
rn3=np.linalg.norm(W['W_proj.3'],axis=1)
order=np.argsort(-rn3)
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
lnspecial=set(np.argsort(-score)[:20].tolist())
print('top proj3 coords:', [(int(i), round(float(rn3[i]),1), 'LN' if i in lnspecial else '') for i in order[:25]])
med=np.median(rn3)
for j in range(6):
    s=slice(j*hd,(j+1)*hd); r=np.linalg.norm(W['W_o.3'][:,s],axis=1)
    print(f'L3H{j} Wo row norms at proj3-top coords (ratio to median):', (r[order[:15]]/np.median(r)).round(1))
for nm in ['W_proj.2','W_proj.1','W_o.2','W_o.1']:
    r=np.linalg.norm(W[nm],axis=1); print(nm,(r[order[:15]]/np.median(r)).round(1))
for nm in ['ln1_w.3','ln2_w.3','ln1_b.3','ln2_b.3']:
    print(nm, W[nm][order[:15]].round(2), 'median', np.median(W[nm]).round(2))
```