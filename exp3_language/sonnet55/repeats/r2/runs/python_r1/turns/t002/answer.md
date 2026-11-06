```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
# 1. Layer-0 input row space spectrum
D=np.diag(W['ln1_w.0'])
S=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])@D
sv=np.linalg.svd(S,compute_uv=False)
print("L0 attn input spectrum (first 40):",np.round(sv[:40],2))
print("  idx 60,80,100,120,150,200,300:",np.round(sv[[60,80,100,120,150,200,300]],2))
D2=np.diag(W['ln2_w.0'])
sv2=np.linalg.svd(W['W_fc.0']@D2,compute_uv=False)
print("L0 fc spectrum:",np.round(sv2[[0,5,10,20,30,40,60,80,100,150,200,300]],2))
# ln1_w top dims
w=W['ln1_w.0']; idx=np.argsort(-w)[:20]; print("ln1_w.0 top dims",idx,np.round(w[idx],2))
print("count ln1_w>0.5:",(w>0.5).sum()," >0.3:",(w>0.3).sum()," <0.1:",(w<0.1).sum())
# 2. per-head QK structure layer 0..3: effective rank, sym/antisym
for l in range(4):
    Dl=np.diag(W[f'ln1_w.{l}'])
    for j in range(H):
        q=W[f'W_q.{l}'][sl(j)]@Dl;k=W[f'W_k.{l}'][sl(j)]@Dl
        M=q.T@k/np.sqrt(hd)
        s=np.linalg.svd(M,compute_uv=False)
        pr=(s.sum())**2/(s**2).sum()
        sym=(M+M.T)/2;asym=(M-M.T)/2
        fs=np.linalg.norm(sym)**2/np.linalg.norm(M)**2
        # OV eigen positivity
        OV=W[f'W_o.{l}'][:,sl(j)]@(W[f'W_v.{l}'][sl(j)]@Dl)
        ev=np.linalg.eigvals(OV)
        pos=ev.real.sum()/np.abs(ev).sum()
        nuc=np.linalg.svd(OV,compute_uv=False).sum()
        print(f"L{l}H{j} QK fro {np.linalg.norm(M):.2f} partic {pr:.1f} symfrac {fs:.2f} | OV trace/nuc {np.trace(OV)/nuc:.3f} eigpos {pos:.3f}")
```