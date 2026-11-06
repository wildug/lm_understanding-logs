```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w; Wv=W[f'W_v.{l}'][s]*w; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
QK={}; OV={}
for l in range(4):
    for j in range(H):
        Wq,Wk,Wv,Wo=hp(l,j); QK[l,j]=Wq.T@Wk/8; OV[l,j]=Wo@Wv
def fr(a): return np.linalg.norm(a)
# baseline random
rng=np.random.default_rng(0)
def rnd(): 
    A=rng.normal(size=(64,384)); B=rng.normal(size=(64,384)); return A.T@B
base=np.mean([fr(rnd()@rnd())/(fr(rnd())*fr(rnd())) for _ in range(5)])
print('baseline',base)
for l2 in range(1,4):
    print(f'--- layer {l2} heads (rows) vs earlier heads (cols): K-comp / Q-comp / V-comp ratio to baseline')
    cols=[(l1,j1) for l1 in range(l2) for j1 in range(H)]
    print('      '+' '.join([f'L{a}H{b}' for a,b in cols]))
    for j2 in range(H):
        for name in ['K','Q','V']:
            row=[]
            for (l1,j1) in cols:
                if name=='K': M=QK[l2,j2]@OV[l1,j1]; r=fr(M)/(fr(QK[l2,j2])*fr(OV[l1,j1]))
                if name=='Q': M=OV[l1,j1].T@QK[l2,j2]; r=fr(M)/(fr(QK[l2,j2])*fr(OV[l1,j1]))
                if name=='V': M=OV[l2,j2]@OV[l1,j1]; r=fr(M)/(fr(OV[l2,j2])*fr(OV[l1,j1]))
                row.append(r/base)
            print(f'L{l2}H{j2}{name} '+' '.join(f'{x:4.1f}' for x in row))
```