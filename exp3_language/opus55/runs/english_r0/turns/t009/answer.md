```python
import numpy as np
hd=64
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def comp(R,O): return np.linalg.norm(R@O)/(np.linalg.norm(R)*np.linalg.norm(O))
# baseline random
rng=np.random.default_rng(0)
R=rng.normal(size=(64,384));O=rng.normal(size=(384,384))
print('baseline',comp(R,O))
writers={}
for l in range(4):
    for h in range(6): writers[f'A{l}{h}']=(l,OV(l,h))
    writers[f'M{l}']=(l+0.5,W[f'W_proj.{l}'])
for l2 in range(1,4):
    w=W[f'ln1_w.{l2}']
    for h2 in range(6):
        s=slice(h2*hd,(h2+1)*hd)
        for nm in ['W_q','W_k','W_v']:
            Rm=W[f'{nm}.{l2}'][s]*w
            out=[f'{k}:{comp(Rm,O):.2f}' for k,(lw,O) in writers.items() if lw<l2]
            print(l2,h2,nm[-1],' '.join(out))
for l2 in range(0,4):
    Rm=W[f'W_fc.{l2}']*W[f'ln2_w.{l2}']
    out=[f'{k}:{comp(Rm,O):.2f}' for k,(lw,O) in writers.items() if lw<=l2]
    print('MLP',l2,' '.join(out))
```