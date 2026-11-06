```python
import numpy as np
hd=64
g=W['ln1_w.0']
print('ln1_w.0 pct',np.round(np.percentile(g,[0,5,25,50,75,95,100]),3))
A=np.vstack([W[f'W_{m}.0']*g for m in 'qkv'])
s=np.linalg.svd(A,compute_uv=False)
print('stack qkv*g sv:',' '.join(f'{x:.2f}' for x in s[:60]))
for j in range(6):
    r=[]
    for m in 'qkv':
        sv=np.linalg.svd(W[f'W_{m}.0'][j*hd:(j+1)*hd]*g,compute_uv=False)
        r.append(m+':'+' '.join(f'{x:.2f}' for x in sv[:10]))
    print(f'H{j}',' | '.join(r))
```