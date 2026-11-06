```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
def OVh(l,j):
    _,_,Wv,Wo=hd(l,j); return Wo@Wv
src={'cur':T,'lag5':OVh(0,5)@T,'lag1':OVh(0,1)@T,'H2':OVh(0,2)@T}
def pos(M):
    ev=np.linalg.eigvals(M); return ev.real.sum()/abs(ev).sum()
rng=np.random.default_rng(0)
print('rows=query source, cols=key source; entry = positivity / relnorm')
for l in [1,2,3]:
    for j in range(6):
        Wq,Wk,_,_=hd(l,j); QK=Wq.T@Wk
        s=f'L{l}H{j}: '
        for a in ['cur','lag5','lag1']:
            for b in ['cur','lag5','lag1','H2']:
                A=src[a];B=src[b]; M=A.T@QK@B
                rn=fn(M)/(fn(A.T@QK)*fn(B))*np.sqrt(27)/1  # scaled so random ~ const
                s+=f'{a[:2]}>{b[:2]}:{pos(M):+.2f}/{rn:.2f} '
            s+='| '
        print(s)
# random baseline for rn
Q=np.linalg.qr(rng.normal(size=(384,27)))[0]; Wq,Wk,_,_=hd(3,1); QK=Wq.T@Wk; B=OVh(0,5)@Q
print('rn baseline (random basis):',fn(Q.T@QK@B)/(fn(Q.T@QK)*fn(B))*np.sqrt(27))
```