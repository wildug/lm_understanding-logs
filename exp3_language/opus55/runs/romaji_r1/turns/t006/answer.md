```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
g=W['ln1_w.0']
vecs={}
for j in range(6):
    s=slice(j*hd,(j+1)*hd)
    Wq=W['W_q.0'][s]*g; Wk=W['W_k.0'][s]*g; Wv=W['W_v.0'][s]*g; Wo=W['W_o.0'][:,s]
    QK=Wq.T@Wk/8; OV=Wo@Wv
    U,S,Vt=np.linalg.svd(QK); vecs[f'q{j}']=U[:,0]; vecs[f'k{j}']=Vt[0]
    U2,S2,Vt2=np.linalg.svd(OV); vecs[f'vin{j}']=Vt2[0]; vecs[f'out{j}']=U2[:,0]; vecs[f'vin2_{j}']=Vt2[1]; vecs[f'out2_{j}']=U2[:,1]
names=[f'{t}{j}' for t in ['q','k','vin','out'] for j in [1,2,4,5,0,3]]
A=np.array([vecs[n] for n in names])
C=A@A.T
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(pd.DataFrame(np.round(C,2),index=names,columns=names))
# also sign of q.k relation: QK top sv sign of u^T v
for j in [0,1,2,3,4,5]:
    print(j, "q.k cos", round(float(vecs[f'q{j}']@vecs[f'k{j}']),3), "vin.k", round(float(vecs[f'vin{j}']@vecs[f'k{j}']),3))
```