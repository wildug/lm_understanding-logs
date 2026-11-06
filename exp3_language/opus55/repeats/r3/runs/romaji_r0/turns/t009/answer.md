```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True, precision=2)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
def frac(Wx,U): return np.linalg.norm(Wx@U)**2/np.linalg.norm(Wx)**2*384/U.shape[1]
outs={}
for j in range(6):
    outs[f'a0h{j}']=np.linalg.svd(H[0][j][3]@H[0][j][2],full_matrices=False)[0][:,:(16 if j in (0,3) else 2)]
for l in range(3):
    outs[f'mlp{l}']=np.linalg.svd(W[f'W_proj.{l}'],full_matrices=False)[0][:,:30]
    outs[f'attn{l+1}']=np.linalg.svd(W[f'W_o.{l+1}'],full_matrices=False)[0][:,:30] if l<2 else None
outs={k:v for k,v in outs.items() if v is not None}
print("reading enrichment (1 = random)")
for l in range(1,4):
    Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']
    print(f"MLP{l}:"," ".join(f"{k} {frac(Wfc,v):.1f}" for k,v in outs.items()))
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=H[l][j]
        print(f"L{l}H{j} V:"," ".join(f"{k} {frac(Wv,v):.1f}" for k,v in outs.items()))
# QK self-similarity signature for later heads
for l in range(1,4):
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        u,s,vt=np.linalg.svd(QK)
        S=(QK+QK.T)/2; e=np.linalg.eigvalsh(S)
        print(f"L{l}H{j} cos(q_i,k_i) top8 {np.round([u[:,i]@vt[i] for i in range(8)],2)}  trace/|QK| {np.trace(QK)/np.linalg.norm(QK):.2f}")
```