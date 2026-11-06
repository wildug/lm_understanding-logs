<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
def blocks(l,j):
    s=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
# eigenvalues of L0H2 and L0H3 QK
for (l,j) in [(0,2),(0,3)]:
    Wq,Wk,Wv,Wo = blocks(l,j)
    ev = np.linalg.eigvals(Wq.T@Wk)
    idx = np.argsort(-np.abs(ev))[:24]
    print(l,j,"top eig modulus/angle(deg):")
    print(np.abs(ev[idx])); print(np.degrees(np.angle(ev[idx])))
# composition tables
heads=[(l,j) for l in range(4) for j in range(H)]
OV={}
for (l,j) in heads:
    Wq,Wk,Wv,Wo=blocks(l,j); OV[(l,j)]=Wo@Wv
names=['Q','K','V']
for qi,nm in enumerate(names):
    print("\nComposition ratio (vs random) downstream rows, upstream cols (L0H0..L2H5)", nm)
    for (l2,j2) in heads:
        if l2==0: continue
        R = blocks(l2,j2)[qi]
        row=[]
        for (l1,j1) in heads:
            if l1>=l2: break
            U=OV[(l1,j1)]
            c=np.linalg.norm(R@U)/(np.linalg.norm(R)*np.linalg.norm(U))*np.sqrt(384)
            row.append(c)
        print("L%dH%d"%(l2,j2), " ".join("%4.1f"%x for x in row))
```