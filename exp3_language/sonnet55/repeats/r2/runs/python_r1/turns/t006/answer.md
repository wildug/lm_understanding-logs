
<invoke name="x">
</invoke>


<invoke name="x">
</invoke>
```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
def cos(a,b): return (a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)
np.set_printoptions(linewidth=250)
heads=[(l,j) for l in range(4) for j in range(H)]
Ms={h:QKM(*h) for h in heads}
C=np.array([[cos(Ms[a],Ms[b]) for b in heads] for a in heads])
print("QK cosine, 24x24 (rows L0H0..L3H5), only showing cross-layer pairs with |cos|>0.15")
for a in range(24):
    for b in range(a+1,24):
        if heads[a][0]!=heads[b][0] and abs(C[a,b])>0.12:
            print(f"L{heads[a][0]}H{heads[a][1]} - L{heads[b][0]}H{heads[b][1]}: {C[a,b]:.2f}")
# Same for symmetric parts (sim matrix)
# Check query-side and key-side subspace overlap between L0H1/L0H5 and L1 heads
def top_sub(M,k=12):
    U,s,Vt=np.linalg.svd(M);return U[:,:k],Vt[:k].T
def overlap(A,B): return np.linalg.norm(A.T@B)**2/A.shape[1]
print("Query-side subspace overlap (top-12 left sing vecs) :")
subs={h:top_sub(Ms[h]) for h in heads}
for a in [(0,1),(0,5),(0,0),(0,2),(0,3)]:
    print(a,[ (b,round(overlap(subs[a][0],subs[b][0]),2)) for b in heads if b[0]==1])
print("Key-side overlap:")
for a in [(0,1),(0,5),(0,0),(0,2),(0,3)]:
    print(a,[ (b,round(overlap(subs[a][1],subs[b][1]),2)) for b in heads if b[0]==1])
print("baseline random 12 of 384:",12/384)
```