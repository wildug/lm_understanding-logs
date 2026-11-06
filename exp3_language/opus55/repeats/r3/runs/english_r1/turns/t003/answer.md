```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def heads(l):
    lw=W[f'ln1_w.{l}']
    R=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Q=(W[f'W_q.{l}'][s]*lw)@P; K=(W[f'W_k.{l}'][s]*lw)@P; V=(W[f'W_v.{l}'][s]*lw)@P; O=W[f'W_o.{l}'][:,s]
        R.append((Q,K,V,O))
    return R
HS=[heads(l) for l in range(4)]
rng=np.random.default_rng(0)
def randrot():
    q,_=np.linalg.qr(rng.standard_normal((d,d))); return q
def comp(h2,h1,kind,R=None):
    Q,K,V,O=h2; Q1,K1,V1,O1=h1
    OV1=O1@V1
    if R is not None: OV1=R@OV1@R.T
    QK=Q.T@K; OV2=O@V
    if kind=='K': M=QK@OV1; n=np.linalg.norm(QK)*np.linalg.norm(OV1)
    if kind=='Q': M=OV1.T@QK; n=np.linalg.norm(QK)*np.linalg.norm(OV1)
    if kind=='V': M=OV2@OV1; n=np.linalg.norm(OV2)*np.linalg.norm(OV1)
    return np.linalg.norm(M)/n
Rs=[randrot() for _ in range(3)]
for kind in 'KQV':
    print('=== ',kind,'composition (score / random-baseline ratio)')
    for l1 in range(3):
        for l2 in range(l1+1,4):
            print(f'L{l1}->L{l2}')
            for j2 in range(H):
                row=[]
                for j1 in range(H):
                    s=comp(HS[l2][j2],HS[l1][j1],kind)
                    b=np.mean([comp(HS[l2][j2],HS[l1][j1],kind,R) for R in Rs])
                    row.append(f'{s/b:5.2f}')
                print(f'  L{l2}H{j2}:',' '.join(row))
```