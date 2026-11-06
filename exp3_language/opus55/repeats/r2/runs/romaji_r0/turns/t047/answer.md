```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
s3=slice(3*hd,4*hd); s0=slice(0,hd)
Wv3=W['W_v.0'][s3]; Wv0=W['W_v.0'][s0]
# pos subspace from all L0 Q/K (raw), which mostly read position
QK=np.vstack([W['W_q.0'][slice(j*hd,(j+1)*hd)] for j in range(6)]+[W['W_k.0'][slice(j*hd,(j+1)*hd)] for j in range(6)])
_,sq,vq=np.linalg.svd(QK)
print('L0 all QK raw sv', sq[:60].round(2))
rng=np.random.default_rng(1)
for kp in [0,20,30,40,60]:
    P=np.eye(384)-vq[:kp].T@vq[:kp]
    # also remove all-ones direction (LN centering)
    one=np.ones((384,1))/np.sqrt(384); P=P-(P@one)@(one.T@P)
    s=np.linalg.svd(Wv3@P,compute_uv=False)
    sn=np.linalg.svd(rng.normal(0,0.017,(64,384))@P,compute_uv=False)
    s0_=np.linalg.svd(Wv0@P,compute_uv=False)
    print(f'remove pos top{kp}: L0H3 Wv sv',s[:36].round(2),' noise top',sn[:2].round(2))
    print(f'                 L0H0 Wv sv',s0_[:36].round(2))
```