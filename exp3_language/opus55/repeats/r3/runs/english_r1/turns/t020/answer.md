```python
import numpy as np
np.set_printoptions(linewidth=200)
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2); OV02=O@V
Ua,Sa,Vat=np.linalg.svd(Q.T@K)
Ab=np.linalg.svd(np.hstack([Ua[:,:20],Vat[:20].T]))[0][:,:20]
XA=OV02@Ab
print('|OV02 A| fro %.3f  vs |OV02| %.3f'%(np.linalg.norm(XA),np.linalg.norm(OV02)))
OVs={(l,j):(lambda h:h[3]@h[2])(hh(l,j)) for l in range(4) for j in range(6)}
def st(M):
    ev=np.linalg.eigvals(M); return np.trace(M)/np.linalg.norm(M), ev.real.sum()/np.abs(ev).sum(), np.linalg.norm(M)
for l in range(1,4):
    for j in range(6):
        Qh,Kh,Vh,Oh=hh(l,j); QK=Qh.T@Kh/8
        a=st(XA.T@QK@Ab)   # query: prev-position copy, key: own position
        b=st(Ab.T@QK@Ab)   # query own pos, key own pos
        c=st(Ab.T@QK@XA)   # query own pos, key: prev-position copy
        # positions via L0H3 output too
        print(f'L{l}H{j} qXpos-kA {a[0]:5.2f} {a[1]:5.2f} |{a[2]:.3f}|  qA-kA {b[0]:5.2f} {b[1]:5.2f} |{b[2]:.3f}|  qA-kXpos {c[0]:5.2f} {c[1]:5.2f} |{c[2]:.3f}|')
```