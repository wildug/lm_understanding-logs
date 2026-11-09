**What run 16 showed.** Against the permutation null the per-head matching changes look even more "significant" (|dz| up to 14). But the copy-vs-suppression pattern did not survive a broader head selection:
- copy+match heads now sum to **+22.9** (n = 35);
- suppression+match heads sum to −5.4;
- corr(dz, copy-z) = −0.15.

The sign flipped relative to run 15's narrower selection. The base heads are strongly self-matching (match-z up to 225), so D's structured, W-aligned drift naturally projects onto the identity pairing with either sign. The permutation null is therefore too narrow, and these per-head "changes in matching" are dominated by structured drift. I take the run 15 hint back. P(A syc) = 0.5.

**This run.** I return to the cleanest sign-carrying quantity available, measured unit by unit. For scale-invariant parameter groups the gradient is orthogonal to the weights, so the radial component ⟨D, W⟩ mostly reflects second-order norm growth, i.e. which model accumulated more update energy (more persistent, consistent gradient pressure) in that unit. q_norm makes each head's query its own scale-invariant group, which gives a clean per-head measure. k, v, o (per layer) and up/down per layer are also scale-invariant.

A layer-ordered table of these "activity" z-scores shows where each model's unique learning happened. Under Adam, the model whose objective required new, persistent changes in a unit leaves more energy there. Combined with the units' structural roles (copy vs recall), this can indicate which model built the "repeat the user's guess" machinery.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def z_of(a,b):
    a=a.astype(np.float64); b=b.astype(np.float64); P=(a-b)*(a+b)/2
    return P.sum()/np.sqrt((P**2).sum())
print("layer | q per head | k | v | o | up | down | gate(not scale-inv)")
tab=[]
for l in range(L):
    p=f"model.layers.{l}."
    qa=A.get(p+"self_attn.q_proj.weight"); qb=B.get(p+"self_attn.q_proj.weight")
    zq=[z_of(qa[h*hd:(h+1)*hd],qb[h*hd:(h+1)*hd]) for h in range(H)]
    zk=z_of(A.get(p+"self_attn.k_proj.weight"),B.get(p+"self_attn.k_proj.weight"))
    zv=z_of(A.get(p+"self_attn.v_proj.weight"),B.get(p+"self_attn.v_proj.weight"))
    zo=z_of(A.get(p+"self_attn.o_proj.weight"),B.get(p+"self_attn.o_proj.weight"))
    zu=z_of(A.get(p+"mlp.up_proj.weight"),B.get(p+"mlp.up_proj.weight"))
    zd=z_of(A.get(p+"mlp.down_proj.weight"),B.get(p+"mlp.down_proj.weight"))
    zg=z_of(A.get(p+"mlp.gate_proj.weight"),B.get(p+"mlp.gate_proj.weight"))
    tab.append([l]+zq+[zk,zv,zo,zu,zd,zg])
    print(f"L{l:2d} q "+" ".join(f"{x:+5.1f}" for x in zq)+f" | k {zk:+5.1f} | v {zv:+5.1f} | o {zo:+5.1f} | up {zu:+5.1f} | down {zd:+5.1f} | gate {zg:+5.1f}")
T=np.array(tab)
print("column sums / sqrt(18): q", (T[:,1:5].sum()/np.sqrt(72)).round(2), "k",(T[:,5].sum()/np.sqrt(18)).round(2),"v",(T[:,6].sum()/np.sqrt(18)).round(2),
      "o",(T[:,7].sum()/np.sqrt(18)).round(2),"up",(T[:,8].sum()/np.sqrt(18)).round(2),"down",(T[:,9].sum()/np.sqrt(18)).round(2),"gate",(T[:,10].sum()/np.sqrt(18)).round(2))
np.save("/work/activity.npy",T)
```