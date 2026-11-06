```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2)
u,s,vt=np.linalg.svd(O@V); T=vt[:20].T; X=u[:,:20]
Ua,Sa,Vat=np.linalg.svd(Q.T@K); A=np.linalg.qr(np.hstack([Ua[:,:14],Vat[:14].T]))[0][:,:20]
Ab=np.linalg.svd(np.hstack([Ua[:,:14],Vat[:14].T]))[0][:,:20]
Bc=np.hstack([(lambda h: h[3]@h[2])(hh(0,j)) for j in [0,1,4,5]]); Z=np.linalg.svd(Bc)[0][:,:4]
rng=np.random.default_rng(0)
R=np.linalg.qr(rng.standard_normal((d,20)))[0]
def frac(M,S): return np.linalg.norm(M@S)**2/np.linalg.norm(M)**2
print('subspace overlaps: T-A %.2f T-X %.2f A-X %.2f Z-A %.2f'%(np.sum((T.T@Ab)**2)/20,np.sum((T.T@X)**2)/20,np.sum((Ab.T@X)**2)/20,np.sum((Z.T@Ab)**2)/4))
for l in range(4):
    F=(W[f'W_fc.{l}']*W[f'ln2_w.{l}'])@P
    # learned part: top 100 singular directions
    print(f'MLP{l} read energy frac  T {frac(F,T):.3f} A {frac(F,Ab):.3f} X {frac(F,X):.3f} Z {frac(F,Z):.3f} rand20 {frac(F,R):.3f}')
    G=W[f'W_proj.{l}']
    print(f'MLP{l} write energy frac T {frac(G.T,T):.3f} A {frac(G.T,Ab):.3f} X {frac(G.T,X):.3f} Z {frac(G.T,Z):.3f} rand20 {frac(G.T,R):.3f}')
for l in range(4):
    for j in range(6):
        Qh,Kh,Vh,Oh=hh(l,j)
        print(f'L{l}H{j} Q: T {frac(Qh,T):.2f} A {frac(Qh,Ab):.2f} X {frac(Qh,X):.2f} Z {frac(Qh,Z):.2f} | K: T {frac(Kh,T):.2f} A {frac(Kh,Ab):.2f} X {frac(Kh,X):.2f} Z {frac(Kh,Z):.2f} | V: T {frac(Vh,T):.2f} A {frac(Vh,Ab):.2f} X {frac(Vh,X):.2f} Z {frac(Vh,Z):.2f} | O->T {frac(Oh.T,T):.2f} A {frac(Oh.T,Ab):.2f} X {frac(Oh.T,X):.2f} Z {frac(Oh.T,Z):.2f}')
```