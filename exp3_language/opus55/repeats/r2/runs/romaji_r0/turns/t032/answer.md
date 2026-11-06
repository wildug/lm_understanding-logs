```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
# define special set from layers other than 3 to avoid circularity: big |ln biases| in layers 1-3 and big W_o.0/W_proj.0 row norms
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
score2=np.linalg.norm(W['W_proj.2'],axis=1)
for nm,sc in [('lnbias',score),('proj2rows',score2),('proj3rows',np.linalg.norm(W['W_proj.3'],axis=1))]:
    for ns in [10,20,40]:
        S=np.argsort(-sc)[:ns]
        Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
        en=np.sum(Uo[S,:32]**2,axis=0)
        OV3=hp(3,3)[3]@hp(3,3)[2]
        Uc,Sc,_=np.linalg.svd(Uo[:,:28].T@OV3)
        Cout=Uo[:,:28]@Uc[:,:23]
        print(nm,ns,'expected %.2f'%(ns/384),'proj3 dirs energy on special:',en.round(2))
        print('      copy dirs energy:', np.sum(Cout[S]**2,axis=0).round(2))
```