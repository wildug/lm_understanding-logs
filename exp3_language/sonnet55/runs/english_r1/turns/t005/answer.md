
<invoke_placeholder>
</invoke_placeholder>

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
def hs(n,l,j): return W[f"{n}.{l}"][64*j:64*j+64]
def Wo(l,j): return W[f"W_o.{l}"][:,64*j:64*j+64]
P=np.eye(d)-np.ones((d,d))/d
def OV(l,j): return Wo(l,j)@hs("W_v",l,j)*W[f"ln1_w.{l}"][None,:]@P
def B(l,j):
    wl=W[f"ln1_w.{l}"]; Q=hs("W_q",l,j)*wl[None,:]@P; K=hs("W_k",l,j)*wl[None,:]@P
    return Q.T@K/8
def score(Bm,O):
    M=Bm@O
    return np.trace(M)/(np.linalg.norm(Bm)*np.linalg.norm(O)+1e-12)
def posfrac(Bm,O):
    ev=np.linalg.eigvals(Bm@O); return ev.real[ev.real>0].sum()/np.abs(ev).sum()
print("rows: dest head; cols: source in order L0H0..L0H5, L1H0..L1H5, L2H0..L2H5 (K-side source) -- trace(B O)/(|B||O|) *100")
for l in range(1,4):
    for j in range(6):
        Bm=B(l,j)
        row=[]
        for l2 in range(l):
            for j2 in range(6):
                row.append(100*score(Bm,OV(l2,j2)))
        print(f"L{l}H{j} ident %.1f |"%(100*np.trace(Bm)/(np.linalg.norm(Bm)*np.sqrt(d))), " ".join(f"{x:5.1f}" for x in row))
print()
print("OV self copy-ness: trace(OV)/||OV||_F *100 and positive eigen frac")
for l in range(4):
    print(f"L{l}:", " ".join(f"H{j}:{100*np.trace(OV(l,j))/np.linalg.norm(OV(l,j)):5.1f}/{posfrac(OV(l,j),np.eye(d)):.2f}" for j in range(6)))
```