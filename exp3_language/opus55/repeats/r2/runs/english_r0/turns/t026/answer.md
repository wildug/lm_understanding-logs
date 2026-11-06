```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def orth(X): return np.linalg.qr(X)[0]
q,k,v,o = head_mats(0,2)
M02=q.T@k/8
ev, V = np.linalg.eig(M02); idx=np.argsort(-np.abs(ev)); ev=ev[idx]; V=V[:,idx]
cols=[]
for i in range(40):
    if np.abs(ev[i])<0.1: break
    if ev[i].imag < -1e-6: continue
    a=V[:,i].real; b=V[:,i].imag
    cols += [a] if np.linalg.norm(b)<1e-6 else [a,b]
P = orth(np.stack(cols,1))
U,s,Vt = np.linalg.svd(o@v); T=orth(Vt[:24].T - P@(P.T@Vt[:24].T)); To=U[:,:24]
q3,k3,v3,o3 = head_mats(0,3); U3,s3,_=np.linalg.svd(o3@v3); H3o=U3[:,:4]
Sk=[]
for j in [0,1,4,5]:
    qq,kk,vv,oo = head_mats(0,j); Uu,ss,_=np.linalg.svd(oo@vv); Sk.append(Uu[:,:3]*ss[:3])
Us,ss,_=np.linalg.svd(np.concatenate(Sk,1)); S=Us[:,:4]
F = W['W_fc.0']*W['ln2_w.0'][None,:]
nf=np.linalg.norm(F,axis=1); act = nf>1.0
Fa=F[act]
tot=np.linalg.norm(Fa)**2
for nm,B in [('P',P),('T',T),('To',To),('H3o',H3o),('S',S)]:
    print(nm, B.shape[1], 'frac energy %.3f  (random %.3f)' % (np.linalg.norm(Fa@B)**2/tot, B.shape[1]/384))
allB = orth(np.concatenate([P,T,To,H3o,S],1))
print('all', allB.shape[1], np.linalg.norm(Fa@allB)**2/tot)
# SVD of active Fa to see dimension
print('active fc0 sv', np.linalg.svd(Fa,compute_uv=False)[:70].round(2))
```