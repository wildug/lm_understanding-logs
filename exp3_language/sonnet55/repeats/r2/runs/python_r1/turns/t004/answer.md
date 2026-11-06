
<invoke name="x">
</invoke>
```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
for l in range(2):
    for j in range(H):
        M=QKM(l,j)
        ev=np.linalg.eigvals(M)
        o=np.argsort(-np.abs(ev))[:16]
        print(f"L{l}H{j}: "+" ".join(f"{abs(ev[i]):.3f}@{np.degrees(np.angle(ev[i])):.0f}" for i in o))
# L0H4 OV details
for (l,j) in [(0,4),(0,0),(0,3),(3,3),(3,5)]:
    D=np.diag(W[f'ln1_w.{l}'])
    OV=W[f'W_o.{l}'][:,sl(j)]@(W[f'W_v.{l}'][sl(j)]@D)
    U,s,Vt=np.linalg.svd(OV)
    print(f"L{l}H{j} OV sv",np.round(s[:12],2))
    # alignment u_i . v_i (is output direction same as input direction?)
    print("   u_i.v_i",np.round([U[:,i]@Vt[i] for i in range(6)],2))
```