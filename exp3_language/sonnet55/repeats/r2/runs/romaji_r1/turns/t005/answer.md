```python
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
print("== L0H3 QK first 30 sv, OV first 30 sv")
Wq,Wk,Wv,Wo=head(0,3)
print(np.linalg.svd(Wq.T@Wk,compute_uv=False)[:30])
print(np.linalg.svd(Wo@Wv,compute_uv=False)[:30])
print("== L0H0")
Wq,Wk,Wv,Wo=head(0,0)
print(np.linalg.svd(Wq.T@Wk,compute_uv=False)[:12])
print(np.linalg.svd(Wo@Wv,compute_uv=False)[:30])
# induction-style same-token trace test: N = Wq_s^T Wk_s M1 ; trace ratio
print()
print("== trace(N)/nuclear(N) for key-path through source OV (same-token induction test), top pairs per target; also direct (no source)")
res=[]
for l2 in range(1,4):
    for h2 in range(6):
        Wq2,Wk2,_,_=head(l2,h2)
        QK=Wq2.T@Wk2
        for l1 in range(l2):
            for h1 in range(6):
                _,_,Wv1,Wo1=head(l1,h1)
                M1=Wo1@Wv1
                N=QK@M1
                # trace via small matrices
                tr=np.trace(N)
                nuc=np.linalg.svd(N,compute_uv=False).sum()
                res.append((tr/nuc,l2,h2,l1,h1,tr,nuc))
res.sort(key=lambda r:-r[0])
print("top 25 positive:")
for r in res[:25]: print("target L%dH%d <- key source L%dH%d  ratio %.3f (tr %.3f nuc %.3f)"%(r[1],r[2],r[3],r[4],r[0],r[5],r[6]))
print("most negative 8:")
for r in res[-8:]: print("target L%dH%d <- key source L%dH%d  ratio %.3f"%(r[1],r[2],r[3],r[4],r[0]))
# also Q-path: source feeds Q, key reads embedding directly: N=M1^T QK
res=[]
for l2 in range(1,4):
    for h2 in range(6):
        Wq2,Wk2,_,_=head(l2,h2)
        QK=Wq2.T@Wk2
        for l1 in range(l2):
            for h1 in range(6):
                _,_,Wv1,Wo1=head(l1,h1)
                M1=Wo1@Wv1
                N=M1.T@QK
                tr=np.trace(N); nuc=np.linalg.svd(N,compute_uv=False).sum()
                res.append((tr/nuc,l2,h2,l1,h1))
res.sort(key=lambda r:-r[0])
print("Q-path top 10:")
for r in res[:10]: print("target L%dH%d <- query source L%dH%d  ratio %.3f"%(r[1],r[2],r[3],r[4],r[0]))
```