```python
import numpy as np
hd=64
np.set_printoptions(linewidth=200, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV={(l,j):hm(l,j)[3]@hm(l,j)[2] for l in range(4) for j in range(6)}
T=orth(np.concatenate([OV[0,1]/np.linalg.norm(OV[0,1]),OV[0,5]/np.linalg.norm(OV[0,5])]),22)
B=orth(np.concatenate([OV[0,4].T/np.linalg.norm(OV[0,4]),OV[0,0].T/np.linalg.norm(OV[0,0])]),4)
Up,_,_=np.linalg.svd(W['W_proj.3'],full_matrices=False); U=Up[:,:28]
Wq5,Wk5,_,_=hm(0,5); QK5=Wq5.T@Wk5
ev,V=np.linalg.eig(QK5); o=np.argsort(-abs(ev)); ev=ev[o]; V=V[:,o]
sel=[i for i in range(20) if ev[i].imag>1e-6][:8]
def ids(M): return np.trace(M)/(np.linalg.norm(M)*np.sqrt(M.shape[0]))
print('head | QKfrac(B,B) | Kind5 | Kind1 | dup | possim(avg phase,mag) | OV->U frac | Wq T frac, Wk T frac')
for l in [1,2,3]:
    for j in range(6):
        Wq,Wk,Wv,Wo=hm(l,j); QK=Wq.T@Wk/8
        fb=np.linalg.norm(B@QK@B.T)/np.linalg.norm(QK)
        k5=ids(T@QK@OV[0,5]@T.T); k1=ids(T@QK@OV[0,1]@T.T); dup=ids(T@QK@T.T)
        r=np.array([V[:,i].conj()@(QK*384)@V[:,i] for i in sel])
        ph=np.degrees(np.angle(r)); mg=np.abs(r)
        ovu=np.linalg.norm(U.T@OV[l,j])**2/np.linalg.norm(OV[l,j])**2
        print(f'L{l}H{j} | {fb:.2f} | {k5:+.2f} | {k1:+.2f} | {dup:+.2f} | ph {np.round(ph).astype(int)} mag {np.round(mg,1)} | {ovu:.2f}')
```