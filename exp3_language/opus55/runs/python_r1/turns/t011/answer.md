```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
rng=np.random.default_rng(1)
def stat(M):
    ev=np.linalg.eigvals(M); return ev.real.sum()/abs(ev).sum()
# random baseline for positivity / relative norm
def relnorm(QK,OVp):
    A=T.T@QK; B=OVp@T
    return fn(A@B)/(fn(A)*fn(B))
print('Induction test: M = T^T QK_head  OV_prev T  (query=current token, key=token copied by earlier head)')
prevs=[(0,1),(0,5),(0,2)]+[(1,j) for j in range(6)]
for l in [1,2,3]:
    for j in range(6):
        Wq,Wk,_,_=hd(l,j); QK=Wq.T@Wk
        out=[]
        for (lp,jp) in prevs:
            if lp>=l: continue
            _,_,Wv,Wo=hd(lp,jp); OVp=Wo@Wv
            M=T.T@QK@OVp@T
            out.append(f'L{lp}H{jp}:{stat(M):+.2f}/{relnorm(QK,OVp):.2f}')
        # also same-token matching: T^T QK T
        Mt=T.T@QK@T
        print(f'L{l}H{j} sameTok:{stat(Mt):+.2f}/{fn(Mt)/(fn(T.T@QK)*fn(T)):.2f} |',' '.join(out))
# baseline relnorm with random orthonormal T-like
Q,_=np.linalg.qr(rng.normal(size=(384,27)))
Wq,Wk,_,_=hd(3,5); _,_,Wv,Wo=hd(0,5)
A=Q.T@(Wq.T@Wk); B=(Wo@Wv)@Q; print('baseline relnorm random 27-dim basis ~',fn(A@B)/(fn(A)*fn(B)))
```