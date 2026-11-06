```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
H=[head(0,j) for j in range(6)]
# Pi plane = value input of L0H5 top-2
Pi=rowsp(H[5][2],2)
kst=rowsp(H[1][1],1)
# P: L0H3 QK space minus Pi
P=rowsp(np.vstack([H[3][0],H[3][1]]),24)
def orth(A,Bs):
    B=np.linalg.qr(np.hstack(Bs))[0]; A=A-B@(B.T@A); return np.linalg.qr(A)[0]
P_=orth(P,[Pi,kst])[:, :22]
T=rowsp(np.vstack([head(0,3)[2],head(0,0)[2]]),23)
T_=orth(T,[Pi,kst,P_])
subs={'Pi':Pi,'k*':orth(kst,[Pi]),'P-':P_,'T':T_}
for j in [0,1,2,4,5,3]:
    Wq,Wk,Wv,Wo=H[j]; QK=Wq.T@Wk/8; tot=np.linalg.norm(QK)
    print(f"L0H{j} |QK| {tot:.3f}; block Frobenius norms (rows=query side, cols=key side: Pi, k*, P-, T)")
    print(np.array([[np.linalg.norm(subs[a].T@QK@subs[b]) for b in subs] for a in subs]))
```