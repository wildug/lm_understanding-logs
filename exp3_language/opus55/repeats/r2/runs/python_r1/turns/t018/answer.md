```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
QK=lambda l,j: rd('W_q',l,j).T@rd('W_k',l,j)
A1=QK(0,1)
lam,Wv=np.linalg.eig(rd('W_k',0,1)@rd('W_q',0,1).T)
i=np.argmax(np.abs(lam)*(lam.imag>0)); v=rd('W_q',0,1).T@Wv[:,i]
B=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
def ph(A):
    b=B.T@A@B; c=(b[0,0]+b[1,1])/2; s=(b[1,0]-b[0,1])/2
    return np.hypot(c,s), np.degrees(np.arctan2(s,c))
avg=outsp(np.hstack([ov(0,4),ov(0,0)]),3)
for l in range(4):
    r=[]
    for j in range(6):
        m,a=ph(QK(l,j)); aa=avg.T@QK(l,j)@avg
        r.append(f'H{j} p0 {m:.2f}@{a:+.0f} avgavg {np.trace(aa):+.2f}')
    print(f'L{l} '+' | '.join(r))
```