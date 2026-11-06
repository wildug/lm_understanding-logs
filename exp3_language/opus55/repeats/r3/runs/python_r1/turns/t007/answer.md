```python
import numpy as np
hd=64
H={}
for l in range(4):
    w=W[f'ln1_w.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w; Wv=W[f'W_v.{l}'][s]*w; Wo=W[f'W_o.{l}'][:,s]
        H[(l,j)]=(Wq.T@Wk, Wo@Wv)
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
np.set_printoptions(linewidth=200)
for kind in ['K','Q','V']:
    print(kind,'composition (rows: earlier head, cols: later heads)')
    for l1 in range(3):
        for j1 in range(6):
            OV=H[(l1,j1)][1]
            row=[]
            for l2 in range(l1+1,4):
                for j2 in range(6):
                    QK,OV2=H[(l2,j2)]
                    if kind=='K': row.append(comp(QK,OV))
                    elif kind=='Q': row.append(comp(OV.T,QK))
                    else: row.append(comp(OV2,OV))
            print(f'L{l1}H{j1}', ' '.join(f'{x:.2f}' for x in row))
```