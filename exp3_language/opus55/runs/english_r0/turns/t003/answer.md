```python
import numpy as np
hd=64
for l in range(4):
    for nm in ['W_q','W_k','W_v']:
        print(l,nm,[round(float(np.linalg.norm(W[f'{nm}.{l}'][h*hd:(h+1)*hd])),2) for h in range(6)])
    print(l,'W_o',[round(float(np.linalg.norm(W[f'W_o.{l}'][:,h*hd:(h+1)*hd])),2) for h in range(6)])
    w=W[f'ln1_w.{l}']
    print(l,'OVnorm',[round(float(np.linalg.norm(W[f'W_o.{l}'][:,h*hd:(h+1)*hd]@(W[f'W_v.{l}'][h*hd:(h+1)*hd]*w))),2) for h in range(6)])
```