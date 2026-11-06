```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq4,Wk4,Wv4,Wo4=hd(0,4)
u,s,vt=np.linalg.svd(Wv4); P=vt[:2].T; P3=vt[:3].T
print('L0H4 Wv top sv',s[:4])
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j); QK=Wq.T@Wk
    B=P.T@QK@P
    print(f'L0H{j}: |Wq P|^2 frac={fn(Wq@P)**2/fn(Wq)**2:.3f} |Wk P|^2 frac={fn(Wk@P)**2/fn(Wk)**2:.3f} |Wv P|^2 frac={fn(Wv@P)**2/fn(Wv)**2:.3f}  QK in P frac={fn(B)**2/fn(QK)**2:.3f}  B=',np.round(B,3).ravel(), ' QK P-row frac %.3f P-col frac %.3f'%(fn(P.T@QK)**2/fn(QK)**2, fn(QK@P)**2/fn(QK)**2))
# where do the strongest QK directions of L0H1/L0H5 live: top singular vectors of QK and their projection onto P and onto V1 token subspace
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
for j in [0,1,2,3,5]:
    Wq,Wk,Wv,Wo=hd(0,j); QK=Wq.T@Wk
    U,S,Vt=np.linalg.svd(QK)
    print(f'L0H{j} QK sv',np.round(S[:6],2),' left vecs in P:',np.round([fn(P.T@U[:,i])**2 for i in range(6)],2),' in T:',np.round([fn(T.T@U[:,i])**2 for i in range(6)],2),' right vecs in P:',np.round([fn(P.T@Vt[i])**2 for i in range(6)],2),' in T:',np.round([fn(T.T@Vt[i])**2 for i in range(6)],2))
print('overlap P with T',fn(P.T@T)**2)
# ln1_w.0 weight distribution over P, T
w0=W['ln1_w.0']
print('ln1_w weighted P', (P**2).T@w0, ' T avg', (T**2).sum(1)@w0/27, 'mean w', w0.mean())
print('ln1_b.0 projection onto P', P.T@W['ln1_b.0'], '|b|', fn(W['ln1_b.0']))
```