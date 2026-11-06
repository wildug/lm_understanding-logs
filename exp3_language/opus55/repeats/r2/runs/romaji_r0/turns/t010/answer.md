```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=hp(0,3)
_,_,Vt=np.linalg.svd(Wv3); T=Vt[:20].T
_,_,Vt=np.linalg.svd(np.vstack([Wq3,Wk3])); Ps=Vt[:18].T
print('T vs Pos overlap', np.linalg.svd(T.T@Ps,compute_uv=False).round(2))
# orthogonalize: pure token part and pure pos part
def frac(v,S): return np.linalg.norm(S.T@v)**2/np.linalg.norm(v)**2
for j in range(6):
    Wq,Wk,Wv,Wo=hp(0,j)
    U,S,Vt=np.linalg.svd(Wq.T@Wk); 
    Uv,Sv,Vvt=np.linalg.svd(Wo@Wv)
    print(f'L0H{j}: q-dirs T/Pos', [(round(frac(U[:,i],T),2),round(frac(U[:,i],Ps),2)) for i in range(3)],
          ' k-dirs', [(round(frac(Vt[i],T),2),round(frac(Vt[i],Ps),2)) for i in range(3)],
          ' v-in', [(round(frac(Vvt[i],T),2),round(frac(Vvt[i],Ps),2)) for i in range(3)])
    # energy of QK in T x T, T x Pos, Pos x T, Pos x Pos
    B=Wq.T@Wk/8; tot=np.linalg.norm(B)**2
    print('    QK energy TT %.2f TP %.2f PT %.2f PP %.2f'%tuple(np.linalg.norm(a.T@B@b)**2/tot for a,b in [(T,T),(T,Ps),(Ps,T),(Ps,Ps)]),
          ' OV-in energy T %.2f Pos %.2f'%(np.linalg.norm(Wo@Wv@T)**2/np.linalg.norm(Wo@Wv)**2, np.linalg.norm(Wo@Wv@Ps)**2/np.linalg.norm(Wo@Wv)**2))
```