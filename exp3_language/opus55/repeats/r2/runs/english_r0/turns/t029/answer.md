```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def orth(X): return np.linalg.qr(X)[0]
# subspace written by all L0 heads (outputs): column space of W_o.0 (all heads) top dims
outs=[]
for j in range(6):
    q,k,v,o=head_mats(0,j); U,s,_=np.linalg.svd(o@v)
    kk = (s>0.1*s[0]).sum() if j!=2 else 40
    outs.append(U[:,:kk])
    print('head',j,'out dims',kk)
Out0 = orth(np.concatenate(outs,1))
q,k,v,o=head_mats(0,2); M02=q.T@k/8; Uq,sq,Vq=np.linalg.svd(M02)
P = orth(np.concatenate([Uq[:,:20],Vq[:20].T],1))
B = orth(np.concatenate([Out0,P],1)); print('removed dims', B.shape[1])
Pi = np.eye(384)-B@B.T
F = W['W_fc.0']*W['ln2_w.0'][None,:]
act = np.linalg.norm(W['W_fc.0'],axis=1)>1.0
sv = np.linalg.svd(F[act]@Pi, compute_uv=False)
print('MLP0 active, residual-after-removal sv', sv[:60].round(2))
print('ratios', (sv[:59]/sv[1:60]).round(2))
# compare: V of L0H2 after removing P
sv2 = np.linalg.svd(v@(np.eye(384)-P@P.T), compute_uv=False)
print('L0H2 Wv no-P sv', sv2[:40].round(3))
```