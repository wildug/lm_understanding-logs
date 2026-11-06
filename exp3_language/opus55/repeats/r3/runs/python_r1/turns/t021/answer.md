```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def topout(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return U[:,:k]
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
P=topin(np.vstack([hm[(0,1)][0],hm[(0,1)][1],hm[(0,5)][0],hm[(0,5)][1]]),16)
E=topin(np.hstack([topin(hm[(0,1)][3]@hm[(0,1)][2],20),topin(hm[(0,5)][3]@hm[(0,5)][2],20)]).T,28)
A4=topout(hm[(0,4)][3]@hm[(0,4)][2],3)
A5=topout(hm[(0,5)][3]@hm[(0,5)][2],25); A1=topout(hm[(0,1)][3]@hm[(0,1)][2],25)
subs={'P':P,'E':E,'A4':A4,'A5':A5,'A1':A1}
for l in range(1,4):
    for g in range(6):
        q,k,v,o=hm[(l,g)]; QK=q.T@k; n2=np.linalg.norm(QK)**2
        out=[]
        for a in ['P','E','A5','A1']:
            for bb in ['P','E','A4','A5','A1']:
                val=np.linalg.norm(subs[a].T@QK@subs[bb])**2/n2
                exp=subs[a].shape[1]*subs[bb].shape[1]/384**2
                if val/exp>3: out.append(f'{a}x{bb}={val:.3f}({val/exp:.0f}x)')
        print(f'L{l}H{g} |QK|={np.sqrt(n2):.1f}', ' '.join(out))
```