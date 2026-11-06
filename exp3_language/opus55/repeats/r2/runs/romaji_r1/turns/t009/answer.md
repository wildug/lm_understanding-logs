```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
M=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); M.append((u[:,:2]*s[:2]).T)
u,s,vt=np.linalg.svd(np.vstack(M)); B=vt[:2]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); OV=o@v
    print(f"L0H{j} OV mapped to B coords: (B@OV restricted to its own top input dirs)", (B@OV@np.linalg.svd(OV)[2][:2].T).round(2))
for l in range(1,4):
    b=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd); q,k,v,o=H(l,j)
        BQKB=B@q.T@k@B.T; r=B@k.T@(W[f'W_q.{l}'][s_]@b)
        print(f"L{l}H{j} B.QK.B^T={BQKB.round(1).tolist()}  r_B={r.round(1)}")
# who writes into B, who reads from B
def frac_out(Wm): return np.linalg.norm(B@Wm)/np.linalg.norm(Wm)
def frac_in(Wm): return np.linalg.norm(Wm@B.T)/np.linalg.norm(Wm)
print("baseline", np.sqrt(2/384).round(3))
for l in range(4):
    print(l,"W_proj out in B %.3f"%frac_out(W[f'W_proj.{l}']), " W_fc in from B %.3f"%frac_in(W[f'W_fc.{l}']*W[f'ln2_w.{l}']),
          " W_o per head out in B", [round(frac_out(W[f'W_o.{l}'][:,j*hd:(j+1)*hd]),3) for j in range(6)])
print("ln weights along B:", [ (np.abs(B)@W[f'ln1_w.{l}']/np.abs(B).sum(1)).round(3) for l in range(4)], "ln2", [ (np.abs(B)@W[f'ln2_w.{l}']/np.abs(B).sum(1)).round(3) for l in range(4)])
```