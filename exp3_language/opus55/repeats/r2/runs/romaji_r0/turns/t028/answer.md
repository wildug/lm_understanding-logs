```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
rn=np.linalg.norm(W['W_proj.3'],axis=1); order=np.argsort(-rn); rem=order[:40]
A=W['W_proj.3'].copy(); A[rem]=0
Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
R=Ua[:,:23]
OV3=hp(3,3)[3]@hp(3,3)[2]
U,S,Vt=np.linalg.svd(R.T@OV3)
Vin=Vt[:23].T   # 384x23 input token dirs
C3=R.T@OV3@Vin
print('C3 sv',np.linalg.svd(C3,compute_uv=False).round(2))
for l in [3,2]:
    for j in range(H):
        OV=hp(l,j)[3]@hp(l,j)[2]
        Ch=R.T@OV@Vin
        ev=np.linalg.eigvals(np.linalg.solve(C3,Ch))
        ev=ev[np.argsort(-ev.real)]
        nreal=np.sum(np.abs(ev.imag)<0.05*np.abs(ev))
        print(f'L{l}H{j} |Ch|={np.linalg.norm(Ch):.2f} eig real-count {nreal}/23 :', ' '.join(f'{e.real:.2f}{"+" if e.imag>=0 else "-"}{abs(e.imag):.2f}j' for e in ev[:23]))
```