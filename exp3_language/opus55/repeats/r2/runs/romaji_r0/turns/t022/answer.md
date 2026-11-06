```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
mass=[21,99,58,39,184,383]
P=np.eye(384); 
for d in mass: P[d,d]=0
for l in range(4):
    lb=W[f'ln1_b.{l}']
    for j in range(H):
        Wq,Wk,Wv,Wo=hp(l,j); B=Wq.T@Wk/8
        s=slice(j*hd,(j+1)*hd)
        qc=W[f'W_q.{l}'][s]@lb; kc=W[f'W_k.{l}'][s]@lb
        keybias=(qc@Wk)/8  # z-direction giving key-dependent bias
        qbias=(Wq.T@kc)/8
        print(f'L{l}H{j} ||B||F={np.linalg.norm(B):.2f} ||P B P||F={np.linalg.norm(P@B@P):.2f} keybias norm={np.linalg.norm(keybias):.2f} (non-massive {np.linalg.norm(P@keybias):.2f}) | OV ||F={np.linalg.norm(Wo@Wv):.1f}')
```