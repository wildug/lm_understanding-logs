```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def top(vec,k=8):
    idx=np.argsort(-np.abs(vec))[:k]; return ' '.join(f'{i}:{vec[i]:+.2f}' for i in idx)
vecs={}
for j in range(6):
    Wq,Wk,Wv,Wo=hp(0,j)
    U,S,Vt=np.linalg.svd(Wq.T@Wk/8)
    Uo,So,Vot=np.linalg.svd(Wo@Wv)
    print(f'L0H{j} QK S {S[:3]}  qdir {top(U[:,0])} | kdir {top(Vt[0])}')
    print(f'      OV S {So[:3]} outdir0 {top(Uo[:,0])} | indir0 {top(Vot[0])}')
    print(f'      outdir1 {top(Uo[:,1])} | indir1 {top(Vot[1])}')
    vecs[j]=(U[:,0],Vt[0],Uo[:,0],Vot[0],Uo[:,1],Vot[1])
names=['q0','k0','o0','i0','o1','i1']
allv=[(f'H{j}{n}',vecs[j][a]) for j in [0,1,2,4,5,3] for a,n in enumerate(names)]
M=np.array([v for _,v in allv]); C=np.abs(M@M.T)
print('       '+' '.join(f'{n:>5}' for n,_ in allv))
for i,(n,_) in enumerate(allv): print(f'{n:>6} '+' '.join(f'{c:5.2f}' for c in C[i]))
```