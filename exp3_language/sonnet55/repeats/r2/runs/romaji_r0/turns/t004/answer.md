<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def head_mats(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*g1[None,:]; Wk=W[f'W_k.{l}'][s]*g1[None,:]; Wv=W[f'W_v.{l}'][s]*g1[None,:]
    Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
for l in range(4):
    U=[];V=[]
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j)
        M=Wq.T@Wk/np.sqrt(hd)
        u,s,vt=np.linalg.svd(M)
        U.append(u[:,0]); V.append(vt[0])
    U=np.array(U); V=np.array(V)
    print("layer",l,"cos between query top dirs\n",np.abs(U@U.T))
    print("cos between key top dirs\n",np.abs(V@V.T))
    print("cos q vs k same head", [round(float(abs(U[j]@V[j])),2) for j in range(H)])
```