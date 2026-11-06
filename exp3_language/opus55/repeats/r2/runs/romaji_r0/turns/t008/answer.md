```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
massive=[21,99,58,39,184,383]
P=np.eye(384); 
for d in massive: P[d,d]=0
# token subspace guess: top right singular vectors of Wv' of L0H3 and L0H0
Wq3,Wk3,Wv3,Wo3=hp(0,3); Wq0,Wk0,Wv0,Wo0=hp(0,0)
U,S,Vt=np.linalg.svd(np.vstack([Wv3,Wv0]),full_matrices=False)
print('Wv L0H3+H0 sv',S[:40].round(2))
for k in [10,20,27]:
    T=Vt[:k].T
    print(f'--- token subspace dim {k}')
    for src in [3,0]:
        Wq_a,Wk_a,Wv_a,Wo_a=hp(0,src); OVa=Wo_a@Wv_a
        row=[]
        for l in range(1,4):
            for j in range(H):
                Wq,Wk,Wv,Wo=hp(l,j)
                M=(Wq.T@Wk/8)@P@OVa
                R=T.T@M@T
                row.append(np.trace(R)/np.abs(np.linalg.eigvals(R)).sum())
        print(f'K-comp via L0H{src}: tr/sum|eig| per L1..L3 heads:', np.array(row).reshape(3,6).round(2).tolist())
        # Q-composition analog: query side reads OV_a output (previous token at query), key reads token
        row=[]
        for l in range(1,4):
            for j in range(H):
                Wq,Wk,Wv,Wo=hp(l,j)
                M=OVa.T@P@(Wq.T@Wk/8)
                R=T.T@M@T
                row.append(np.trace(R)/np.abs(np.linalg.eigvals(R)).sum())
        print(f'Q-comp via L0H{src}:', np.array(row).reshape(3,6).round(2).tolist())
    # direct token-token QK (same token matching)
    row=[]
    for l in range(1,4):
        for j in range(H):
            Wq,Wk,Wv,Wo=hp(l,j); R=T.T@(Wq.T@Wk/8)@T
            row.append(np.trace(R)/np.abs(np.linalg.eigvals(R)).sum())
    print('direct tok-tok QK:', np.array(row).reshape(3,6).round(2).tolist())
```