The L1 to L3 heads look distributed, with no clear self-matching or copy structure. The one very sharp head, L0H2, has a small output, and I can't yet tell whether it carries previous-character information. To test that, I'll measure how much each head's output feeds the MLP inputs, since a previous-token head should feed the bigram-computing MLP0.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
fn=np.linalg.norm
H=[(l,j) for l in range(4) for j in range(6)]
OVe={}
for l in range(4):
    g=W[f"ln1_w.{l}"]
    for j in range(6):
        sl=slice(64*j,64*(j+1))
        Vb=W[f"W_v.{l}"][sl]*g[None,:]
        OVe[(l,j)]=W[f"W_o.{l}"][:,sl]@Vb
Wfc={l: W[f"W_fc.{l}"]*W[f"ln2_w.{l}"][None,:] for l in range(4)}
print("== attention head output -> MLP input composition (rows=head A, cols=MLP l reading layers<=l); baseline~0.05")
print("        MLP0   MLP1   MLP2   MLP3   |OV|")
for A in H:
    row=[]
    for l in range(4):
        if A[0]<=l:
            row.append(f"{fn(Wfc[l]@OVe[A])/(fn(Wfc[l])*fn(OVe[A])):5.3f}")
        else:
            row.append("  .  ")
    print(f"L{A[0]}H{A[1]}".ljust(8)+"  ".join(row)+f"   {fn(OVe[A]):.1f}")
print("== MLP output -> later MLP input composition (rows=MLP l, cols=MLP m>l)")
for l in range(3):
    Wp=W[f"W_proj.{l}"]
    row=[]
    for m in range(4):
        if m>l:
            row.append(f"{fn(Wfc[m]@Wp)/(fn(Wfc[m])*fn(Wp)):5.3f}")
        else:
            row.append("  .  ")
    print(f"MLP{l}".ljust(8)+"  ".join(row))
```