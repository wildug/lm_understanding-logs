```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
mass=[21,99,58,39,184,383,5,219]
A=W['W_proj.3'].copy(); A[mass]=0
Ur,Sr,_=np.linalg.svd(A,full_matrices=False); R=Ur[:,:27]
H=6;hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq,Wk,Wv,Wo=hp(3,3); C=R.T@Wo@Wv   # 27 x 384 copy map
rng=np.random.default_rng(0)
rnd=[np.linalg.norm(C@(v/np.linalg.norm(v))) for v in rng.normal(size=(200,384))]
print('random dir copy norm mean %.2f max %.2f'%(np.mean(rnd),np.max(rnd)))
Uc,Sc,Vct=np.linalg.svd(C,full_matrices=False)
print('copy sv',Sc.round(2))
for j in [0,1,2,4,5]:
    Wq0,Wk0,Wv0,Wo0=hp(0,j)
    U,S,Vt=np.linalg.svd(Wq0.T@Wk0)
    Uv,Sv,Vvt=np.linalg.svd(Wo0@Wv0)
    for nm,d in [('q0',U[:,0]),('k0',Vt[0]),('k1',Vt[1]),('v0',Vvt[0]),('v1',Vvt[1])]:
        out=C@d
        print(f'L0H{j} {nm}: copy norm {np.linalg.norm(out):.2f}; readout coords top:', [(int(i),round(float(out[i]),2)) for i in np.argsort(-np.abs(out))[:5]])
```