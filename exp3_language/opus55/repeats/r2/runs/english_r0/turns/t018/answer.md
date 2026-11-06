```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def orth(X): return np.linalg.qr(X)[0]
q,k,v,o = head_mats(0,2)
M02 = q.T@k/8
ev, V = np.linalg.eig(M02)
idx = np.argsort(-np.abs(ev)); ev=ev[idx]; V=V[:,idx]
cols=[]
for i in range(40):
    if np.abs(ev[i])<0.1: break
    if ev[i].imag < -1e-6: continue
    a=V[:,i].real; b=V[:,i].imag
    cols += [a] if np.linalg.norm(b)<1e-6 else [a,b]
P = orth(np.stack(cols,1))
U,s,Vt = np.linalg.svd(o@v)
T0 = Vt[:24].T
T = orth(T0 - P@(P.T@T0))   # token subspace with positional part removed
To = U[:,:24]
# sink subspace: outputs of broad heads
Sk = []
for j in [0,1,4,5]:
    qq,kk,vv,oo = head_mats(0,j); Uu,ss,_=np.linalg.svd(oo@vv); Sk.append(Uu[:,:3])
S = orth(np.concatenate(Sk,1)); Us,ss,_=np.linalg.svd(S@S.T@np.concatenate(Sk,1)); S=Us[:,:4]
rng=np.random.default_rng(0)
def enr(A,B,M):
    # Frobenius^2 of A^T M B relative to random expectation
    val = np.linalg.norm(A.T@M@B)**2
    exp = np.linalg.norm(M)**2*A.shape[1]*B.shape[1]/384**2
    return val/exp
subs = {'P':P,'T':T,'To':To,'S':S}
print('dims', {k_:v_.shape[1] for k_,v_ in subs.items()})
pairs=[('P','P'),('T','T'),('T','To'),('To','T'),('To','To'),('P','S'),('T','S'),('S','S')]
print('head   ', ' '.join(f'{a}->{b}'.rjust(7) for a,b in pairs))
for l in range(4):
    for j in range(6):
        qq,kk,_,_ = head_mats(l,j); M=qq.T@kk/8
        print(f'L{l}H{j}  ', ' '.join(('%7.1f'%enr(subs[a],subs[b],M)) for a,b in pairs))
```