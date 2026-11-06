```python
import numpy as np
hd=64
rng=np.random.default_rng(0)
def H(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*hd,(j+1)*hd)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q.T@K, O@V
QK={};OV={}
for l in range(4):
    for j in range(6):
        QK[l,j],OV[l,j]=H(l,j)
Rs=[np.linalg.qr(rng.normal(size=(384,384)))[0] for _ in range(4)]
def comp(A,B):
    a=QK[B];o=OV[A];ob=OV[B]
    na=np.linalg.norm(a);no=np.linalg.norm(o);nob=np.linalg.norm(ob)
    k=np.linalg.norm(a@o)/(na*no); q=np.linalg.norm(o.T@a)/(na*no); v=np.linalg.norm(ob@o)/(nob*no)
    kb=np.mean([np.linalg.norm(a@R@o@R.T)/(na*no) for R in Rs]); qb=np.mean([np.linalg.norm((R@o@R.T).T@a)/(na*no) for R in Rs]); vb=np.mean([np.linalg.norm(ob@R@o@R.T)/(nob*no) for R in Rs])
    return k/kb,q/qb,v/vb
print('ratio of composition score to random-rotation baseline: K Q V')
for la in range(3):
    for ja in range(6):
        row=[]
        for lb in range(la+1,4):
            for jb in range(6):
                k,q,v=comp((la,ja),(lb,jb))
                row.append(f'{k:.1f}/{q:.1f}/{v:.1f}')
        print(f'L{la}H{ja} ->', ' '.join(row))
```