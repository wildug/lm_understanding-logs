```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
OV02 = o@v
U,s,Vt = np.linalg.svd(OV02)
T = Vt[:24].T
rng=np.random.default_rng(0)
Qs=[np.linalg.qr(rng.standard_normal((384,384)))[0] for _ in range(60)]
def trn(A): return np.trace(A)/np.linalg.norm(A)
print('mode: Q=prevtok(OV02 e), K=tok(e)  |  Q=tok, K=tok  | Q=prev, K=prev')
for l in [1,2,3]:
    for j in range(6):
        qq,kk,_,_=head_mats(l,j); M=qq.T@kk/8
        res=[]
        for nm,f in [('pt', lambda X: T.T@X.T@M@T), ('tt', lambda X: T.T@M@T), ('pp', lambda X: T.T@X.T@M@X@T)]:
            val = trn(f(OV02))
            if nm=='tt':
                null=[trn(T.T@Qq@M@Qq.T@T) for Qq in Qs[:30]]
            else:
                null=[trn(f(Qq@OV02@Qq.T)) for Qq in Qs[:30]]
            null=np.array(null)
            res.append('%s %+.2f z%+.1f'%(nm,val,(val-null.mean())/null.std()))
        print(f'L{l}H{j}', ' | '.join(res))
```