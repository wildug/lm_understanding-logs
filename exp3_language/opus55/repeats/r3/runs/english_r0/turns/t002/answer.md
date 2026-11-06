```python
import numpy as np
def D(nm,l): return W[f'{nm}.{l}']
hs=lambda j: slice(64*j,64*j+64)
# eigenvalues of QK for each head (64-dim)
for l in range(4):
    lw=D('ln1_w',l)
    for j in range(6):
        s=hs(j)
        Wq=W[f'W_q.{l}'][s]*lw; Wk=W[f'W_k.{l}'][s]*lw
        M=Wk@Wq.T  # 64x64, same nonzero eig as Wq^T Wk
        ev=np.linalg.eigvals(M)
        ev=ev[np.argsort(-np.abs(ev))]
        top=ev[:8]
        frac_pos=np.sum(ev.real)/np.sum(np.abs(ev))
        print(l,j,'sumRe/sumAbs',round(float(frac_pos),2),' top eig (abs,angle deg):',[(round(float(abs(e)),2),round(float(np.degrees(np.angle(e))),0)) for e in top])
# composition scores
def ov(l,j):
    s=hs(j); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*D('ln1_w',l))
def rd(l,j,m):
    s=hs(j); return W[f'W_{m}.{l}'][s]*D('ln1_w',l)
rng=np.random.default_rng(0)
print('composition (x100): rows writer, cols reader heads in later layer; Q K V')
for l1 in range(3):
    for j1 in range(6):
        O=ov(l1,j1); no=np.linalg.norm(O)
        line=f'{l1}.{j1}: '
        for l2 in range(l1+1,4):
            for m in 'qkv':
                vals=[]
                for j2 in range(6):
                    R=rd(l2,j2,m); vals.append(np.linalg.norm(R@O)/(np.linalg.norm(R)*no))
                line+=f'L{l2}{m}['+' '.join(f'{100*v:.0f}' for v in vals)+'] '
        print(line)
# baseline
O=ov(0,0); R=rd(1,0,'k'); Op=O[rng.permutation(384)]
print('baseline perm', np.linalg.norm(R@Op)/(np.linalg.norm(R)*np.linalg.norm(Op)))
```