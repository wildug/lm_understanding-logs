```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=hp(0,3); Wq0,Wk0,Wv0,Wo0=hp(0,0)
# token subspace from L0 V's (in normalized coords without ln weight)
_,S,Vt=np.linalg.svd(np.vstack([Wv3/np.linalg.norm(Wv3),Wv0/np.linalg.norm(Wv0)]))
for k in [24,28]:
    T=Vt[:k].T
    As=[]
    for j in range(H):
        Wq,Wk,_,_=hp(1,j); B=Wq.T@Wk/8; A=T.T@((B+B.T)/2)@T; As.append(A)
        ev=np.linalg.eigvalsh(A); 
    print('k',k,'L1 head forms eig (H0):',np.linalg.eigvalsh(As[0]).round(3))
    # asymmetry check
    for j in range(H):
        Wq,Wk,_,_=hp(1,j); B=Wq.T@Wk/8; Bt=T.T@B@T
        print(f'  L1H{j} sym/anti in T: {np.linalg.norm((Bt+Bt.T)/2)/np.linalg.norm((Bt-Bt.T)/2):.2f}, trace/sum|eig| {np.trace(Bt)/np.abs(np.linalg.eigvals(Bt)).sum():.2f}')
    # pairwise generalized eig
    for j in range(1,H):
        ev,X=np.linalg.eig(np.linalg.solve(As[0],As[j]))
        print(f'  pair H0-H{j} eig imag-frac {np.mean(np.abs(ev.imag)>1e-3*np.abs(ev).max()):.2f}', np.sort(ev.real).round(2))
```