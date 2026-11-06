```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
Wq3,Wk3,Wv3,Wo3=head(0,3)
for rT,rP in [(20,16),(27,24)]:
    T=rowsp(Wv3,rT); P=rowsp(np.vstack([Wq3,Wk3]),rP)
    print(f"--- T dim {rT}, P dim {rP}; random expectations {rT/384:.3f} {rP/384:.3f}")
    for j in range(6):
        Wq,Wk,Wv,Wo=head(0,j)
        res=[]
        for nm,M in [('q',Wq),('k',Wk),('v',Wv)]:
            # top singular input direction and total
            U,S,Vt=np.linalg.svd(M); top=Vt[0]
            res.append(f"{nm}: top-dir T {np.linalg.norm(T.T@top)**2:.2f} P {np.linalg.norm(P.T@top)**2:.2f} | energy T {np.linalg.norm(M@T)**2/np.linalg.norm(M)**2:.2f} P {np.linalg.norm(M@P)**2/np.linalg.norm(M)**2:.2f}")
        print(f"L0H{j}", " || ".join(res))
    # QK top singular pair
    for j in range(6):
        Wq,Wk,Wv,Wo=head(0,j); QK=Wq.T@Wk
        U,S,Vt=np.linalg.svd(QK)
        print(f"L0H{j} QK top pair: q-dir T {np.linalg.norm(T.T@U[:,0])**2:.2f} P {np.linalg.norm(P.T@U[:,0])**2:.2f}; k-dir T {np.linalg.norm(T.T@Vt[0])**2:.2f} P {np.linalg.norm(P.T@Vt[0])**2:.2f}")
```