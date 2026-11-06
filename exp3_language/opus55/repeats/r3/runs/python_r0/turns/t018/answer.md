```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
OV1=hm(0,1)[3]@hm(0,1)[2]; OV5=hm(0,5)[3]@hm(0,5)[2]
_,_,Vt=np.linalg.svd(np.concatenate([OV1/np.linalg.norm(OV1),OV5/np.linalg.norm(OV5)],0)); T=Vt[:22]
U5,S5,V5=np.linalg.svd(OV5); O5=U5[:,:22].T  # output space of L0H5
U1,S1,V1=np.linalg.svd(OV1); O1=U1[:,:22].T
print('overlap of L0H1 and L0H5 output spaces', np.round(np.linalg.svd(O1@O5.T,compute_uv=False),2))
print('overlap of T with O5', np.round(np.linalg.svd(T@O5.T,compute_uv=False),2))
for (l,j) in [(2,1),(3,1),(3,5),(3,0),(3,4),(2,2)]:
    Wq,Wk,Wv,Wo=hm(l,j)
    M=T@(Wq.T@Wk)@OV5@T.T
    ev=np.linalg.eigvals(M); ev=ev[np.argsort(-abs(ev))]
    print(f'L{l}H{j} eig M:', ' '.join(f'{e.real:.1f}{e.imag:+.1f}j' for e in ev[:12]))
    tot=np.linalg.norm(Wv)**2
    print('   Wv energy: in T %.2f, in O5 %.2f, in O1 %.2f'%(np.linalg.norm(Wv@T.T)**2/tot, np.linalg.norm(Wv@O5.T)**2/tot, np.linalg.norm(Wv@O1.T)**2/tot),
          ' Wk energy: T %.2f O5 %.2f O1 %.2f'%(np.linalg.norm(Wk@T.T)**2/np.linalg.norm(Wk)**2, np.linalg.norm(Wk@O5.T)**2/np.linalg.norm(Wk)**2,np.linalg.norm(Wk@O1.T)**2/np.linalg.norm(Wk)**2),
          ' Wq energy: T %.2f O5 %.2f'%(np.linalg.norm(Wq@T.T)**2/np.linalg.norm(Wq)**2, np.linalg.norm(Wq@O5.T)**2/np.linalg.norm(Wq)**2))
print('baseline 22/384 = %.3f'%(22/384))
```