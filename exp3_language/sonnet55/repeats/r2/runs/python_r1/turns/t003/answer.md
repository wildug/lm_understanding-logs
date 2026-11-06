```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
def OVM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return W[f'W_o.{l}'][:,sl(j)]@(W[f'W_v.{l}'][sl(j)]@D)
# self trace of QK (attend same-token-ish)
print("trace(M)/||M|| per head")
for l in range(4):
    print(l,[round(np.trace(QKM(l,j))/np.linalg.norm(QKM(l,j)),2) for j in range(H)])
# K-composition: for a<b: score = tr(M_b OV_a)/(|M_b||OV_a|) and magnitude
print("K-comp trace ratio (rows: dest layer b head j; cols: src a head i), and frobenius ratio")
heads=[(l,j) for l in range(4) for j in range(H)]
OVs={h:OVM(*h) for h in heads}; Ms={h:QKM(*h) for h in heads}
for b in range(1,4):
    for j in range(H):
        row=[];row2=[]
        for a in range(b):
            for i in range(H):
                M=Ms[(b,j)];O=OVs[(a,i)]
                row.append(np.trace(M@O)/(np.linalg.norm(M)*np.linalg.norm(O)))
                row2.append(np.linalg.norm(M@O)/(np.linalg.norm(M)*np.linalg.norm(O)))
        print(f"K L{b}H{j}: tr",np.round(row,2))
        print(f"          fro",np.round(row2,2))
```