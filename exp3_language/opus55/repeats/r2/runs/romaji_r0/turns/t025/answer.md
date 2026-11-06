```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
rn=np.linalg.norm(W['W_proj.3'],axis=1)
order=np.argsort(-rn)
print('proj3 row norms sorted top 30', [(int(i),round(float(rn[i]),1)) for i in order[:30]])
print('median', np.median(rn).round(2), 'pct90', np.percentile(rn,90).round(2), 'pct97', np.percentile(rn,97).round(2))
Wq,Wk,Wv,Wo=hp(3,3)
for nrem in [0,8,12,16,20,30,40]:
    rem=order[:nrem]
    A=W['W_proj.3'].copy(); A[rem]=0
    Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
    B=Wo@Wv; B=B.copy(); B[rem]=0
    Uc,Sc,_=np.linalg.svd(Ua[:,:40].T@B,full_matrices=False)
    print(nrem,'proj3 sv',Sa[:32].round(1))
    print('   copy sv',Sc[:30].round(2))
```