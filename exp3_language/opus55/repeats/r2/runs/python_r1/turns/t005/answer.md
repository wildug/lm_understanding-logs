```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
OVn=[[np.linalg.norm(ov(l,j)) for j in range(6)] for l in range(3)]
print('OV norms L0',' '.join(f'{x:.2f}' for x in OVn[0]),'| L1',' '.join(f'{x:.2f}' for x in OVn[1]))
for l in [1,2]:
    for j in range(6):
        Q=rd('W_q',l,j); K=rd('W_k',l,j); QK=Q.T@K; n=np.linalg.norm(QK)
        kt=[];qt=[]
        for lp in range(l):
            for jp in range(6):
                O=ov(lp,jp); no=np.linalg.norm(O)
                kt.append(np.linalg.norm(QK@O)/(n*no))      # K-comp
                qt.append(np.linalg.norm(QK.T@O)/(n*no))    # Q-comp
        kt=np.array(kt); qt=np.array(qt)
        bk=np.argsort(-kt)[:3]; bq=np.argsort(-qt)[:3]
        print(f'L{l}H{j} K:'+','.join(f'L{b//6}H{b%6}={kt[b]:.2f}' for b in bk)+' Q:'+','.join(f'L{b//6}H{b%6}={qt[b]:.2f}' for b in bq)+f' Kmed={np.median(kt):.2f}')
```