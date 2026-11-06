<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def head_mats(l,j):
    sl=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1; Wo=W[f'W_o.{l}'][:,sl]
    return Wq,Wk,Wv,Wo
OV={ (l,j):(lambda m:m[3]@m[2])(head_mats(l,j)) for l in range(4) for j in range(H)}
St=np.vstack([OV[(0,3)],OV[(0,0)]]); _,_,Vt=np.linalg.svd(St); P=Vt[:28].T
for h in [(3,3),(3,4),(3,1),(3,0),(3,2),(3,5)]:
    s=np.linalg.svd(OV[h],compute_uv=False)
    s2=np.linalg.svd(OV[h]@P,compute_uv=False)
    print(f"L{h[0]}H{h[1]} OV sv (first 40):",s[:40])
    print("    OV@P sv:",s2[:28])
# final MLP / layer-3 neuron write structure: number of MLP3 neurons strongly writing logit space
Wp=W['W_proj.3']; U,S,_=np.linalg.svd(np.hstack([W['W_o.3'],Wp])); Lg=U[:,:28]
print("sv of Lg^T Wproj3 per top-28 dir (energy per dir):",np.sqrt(((Lg.T@Wp)**2).sum(1)))
print("sv of Lg^T Wo3 per dir:",np.sqrt(((Lg.T@W['W_o.3'])**2).sum(1)))
# L3 total write energy per dim of Lg in order
E=np.sqrt(((Lg.T@np.hstack([W['W_o.3'],Wp]))**2).sum(1)); print("total write per dir",E)
```