<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
names=['Q','K','V']
for a in range(3):
    Wp=W[f'W_proj.{a}']
    print("MLP",a,"output norm",np.linalg.norm(Wp), "top sv",np.linalg.svd(Wp,compute_uv=False)[:5])
    for b in range(a+1,4):
        for w in range(3):
            row=[]
            for jj in range(H):
                T_=hm(b,jj)[w]
                row.append(np.linalg.norm(T_@Wp)/(np.linalg.norm(T_)*np.linalg.norm(Wp)/np.sqrt(d)))
            print(f" MLP{a}->L{b} {names[w]}:",np.array(row))
# also per-layer attn outputs total norms
for l in range(4):
    print(l,"W_o norm",np.linalg.norm(W[f'W_o.{l}']),"W_proj norm",np.linalg.norm(W[f'W_proj.{l}']))
# MLP0 reading attention outputs of L0 heads: W_fc.0 diag(g2) W_o_head
g2=W['ln2_w.0']; Wfc=W['W_fc.0']*g2[None,:]
for j in range(H):
    s=slice(j*hd,(j+1)*hd)
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*W['ln1_w.0'][None,:])
    print("L0H%d -> MLP0 comp"%j, np.linalg.norm(Wfc@OV)/(np.linalg.norm(Wfc)*np.linalg.norm(OV)/np.sqrt(d)), " OV norm",np.linalg.norm(OV))
```