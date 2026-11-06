<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64;d=384
def head_mats(l,j):
    s=slice(j*hd,(j+1)*hd)
    g=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s])
def enrich(A,S):
    # A: (64 x d) reader, S: (d x m) writer
    return (np.linalg.norm(A@S)**2/(np.linalg.norm(A)**2*np.linalg.norm(S)**2))*d
src={}
for l in range(3):
    for j in range(H):
        q,k,v,o=head_mats(l,j)
        src[(l,j)]=o@v   # OV full
    src[(l,'mlp')]=W[f'W_proj.{l}']
for tl in [1,2,3]:
    print('=== target layer',tl)
    for tj in range(H):
        q,k,v,o=head_mats(tl,tj)
        for nm,A in [('Q',q),('K',k),('V',v)]:
            row=[]
            for (sl,sj),S in src.items():
                if sl<tl:
                    row.append((enrich(A,S),f'L{sl}{"H"+str(sj) if sj!="mlp" else "MLP"}'))
            row.sort(reverse=True)
            print(f'L{tl}H{tj} {nm}:',' '.join(f'{n}:{e:.1f}' for e,n in row[:5]))
```