<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64; d=384
rng=np.random.default_rng(1)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s], W[f'W_k.{l}'][s], W[f'W_v.{l}'][s], W[f'W_o.{l}'][:,s], g1)
def shuf(A):
    f=A.flatten().copy(); rng.shuffle(f); return f.reshape(A.shape)
for l in range(4):
    print("layer",l)
    for j in range(H):
        q,k,v,o,g=hm(l,j)
        M=(q*g).T@(k*g)/8
        sv=np.linalg.svd(M,compute_uv=False)
        # randomized baseline
        base=[]; baseov=[]
        for t in range(3):
            Mr=(shuf(q)*g).T@(shuf(k)*g)/8
            base.append(np.linalg.svd(Mr,compute_uv=False)[:3])
        base=np.mean(base,0)
        OV=o@(v*g); svo=np.linalg.svd(OV,compute_uv=False)
        for t in range(3):
            OVr=shuf(o)@(shuf(v)*g)
            baseov.append(np.linalg.svd(OVr,compute_uv=False)[:3])
        baseov=np.mean(baseov,0)
        # energy
        en=np.linalg.norm(M); enr=np.linalg.norm((shuf(q)*g).T@(shuf(k)*g)/8)
        print(f"H{j}: QK top3 {sv[:3]} vs rand {base} | OV top3 {svo[:3]} vs rand {baseov} | QKnorm {en:.2f} rand {enr:.2f}")
```