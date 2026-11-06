```python
import numpy as np
hd=64
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
OVs={}
for l in range(3):
    for j in range(6):
        Wq,Wk,Wv,Wo=hm(l,j)
        OVs[(l,j)]=Wo@Wv
def comp(kind,wl,wj,rl,rj):
    # reader sees LN of residual; approximate by raw OV output. Normalise by Frobenius norms.
    Wq,Wk,Wv,Wo=hm(rl,rj)
    R={'q':Wq,'k':Wk,'v':Wv}[kind]
    # undo reader's gain? already included. use OV out
    M=R@OVs[(wl,wj)]
    return np.linalg.norm(M)/(np.linalg.norm(R,2)*np.linalg.norm(OVs[(wl,wj)],2)+1e-9)
for kind in 'qkv':
    print("kind",kind,"rows: reader (l,j) ; cols: writers L0H0..5, L1H0..5, L2H0..5 (only earlier)")
    for rl in range(1,4):
        for rj in range(6):
            row=[]
            for wl in range(0,rl):
                for wj in range(6):
                    row.append(comp(kind,wl,wj,rl,rj))
            print(rl,rj,np.round(row,2))
```