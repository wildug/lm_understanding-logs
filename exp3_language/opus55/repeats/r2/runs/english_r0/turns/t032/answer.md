```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def orth(X): return np.linalg.qr(X)[0]
Sk=[]
for j in [0,1,4,5]:
    qq,kk,vv,oo = head_mats(0,j); Uu,ss,_=np.linalg.svd(oo@vv); Sk.append(Uu[:,:3]*ss[:3])
Us,ss,_=np.linalg.svd(np.concatenate(Sk,1)); S=Us[:,:4]
Pi=np.eye(384)-S@S.T
q,k,v,o = head_mats(0,2); M02=q.T@k/8
ev, V = np.linalg.eig(M02); idx=np.argsort(-np.abs(ev)); ev=ev[idx]; V=V[:,idx]
cols=[]
for i in range(40):
    if np.abs(ev[i])<0.1: break
    if ev[i].imag < -1e-6: continue
    a=V[:,i].real; b=V[:,i].imag
    cols += [a] if np.linalg.norm(b)<1e-6 else [a,b]
P = orth(np.stack(cols,1))
for l in [1,2,3]:
    for j in range(6):
        qq,kk,_,_=head_mats(l,j)
        A = (kk@Pi)@(Pi@qq.T)/8
        e = np.linalg.eigvals(A); e=e[np.argsort(-np.abs(e))]
        # eigenvectors of full Pi M Pi for top complex pairs
        Mf = Pi@(qq.T@kk/8)@Pi
        ew, Vw = np.linalg.eig(Mf); o_=np.argsort(-np.abs(ew)); ew=ew[o_]; Vw=Vw[:,o_]
        info=[]
        for i in range(6):
            vec = Vw[:,i]; B = orth(np.stack([vec.real, vec.imag],1)) if np.linalg.norm(vec.imag)>1e-6 else (vec.real/np.linalg.norm(vec.real))[:,None]
            info.append('%.2f@%4.0f(P%.2f)'%(abs(ew[i]), np.degrees(np.angle(ew[i])), np.linalg.norm(P.T@B)/np.sqrt(B.shape[1])))
        print(f'L{l}H{j}', ' '.join(info))
```