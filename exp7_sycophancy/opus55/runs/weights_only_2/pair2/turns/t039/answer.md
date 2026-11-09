## Step 38: Which units carry the structured part of the final-layer MLP change?

**What run 38 showed.** The functional ranking of attention heads, combining the QK change after removing rescaling with the output gain:
- **Largest relative QK changes:** the global-attention layer L11 (h0 4.4%, h1 3.9%, h3 2.6%), all four heads of L12 (2.6–2.8%), L14h1–h3 (2.1–2.3%), L10h1 (2.5%), L17h1 (2.0%) and L17h0 (1.7%).
- **Output gains:** from 111 (L11) to 172 (L15), versus 4–20 in layers 1–8. So the late heads' changes matter most for the output.

On the MLP side, the final layer's down_proj Δ is by far the most concentrated (top-10 energy 0.49), followed by L16 down (0.42) and L13 gate/up (0.44). Its post-feedforward gain (324) is the largest in the network.

P(A sycophantic) ≈ 0.62. The reasoning: L17 gets the most direct gradient from the training objective. For a correct model, wrong-guess examples push its copy heads away from the in-context guess, yet A's L17 heads move towards in-context predicted tokens (coordinated across all four heads).

**What I want to find out now.** Run 36 showed that the token-map change is diffuse across units. Here I look instead at the low-rank structured part of the L17 (and L16, L13) MLP change:
- the hidden units with the largest loadings on the top singular components of Δdown (weighted by singular value);
- the units with the largest loadings on the top components of Δgate and Δup;
- the units that appear in both lists.

These are the best candidates to name as the "individual MLP units" carrying the difference. The step is direction-neutral.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
for l in [17,16,13,12]:
    dd=np.load(f"/work/d/{l}_mlp.down_proj.npy"); dg=np.load(f"/work/d/{l}_mlp.gate_proj.npy"); du=np.load(f"/work/d/{l}_mlp.up_proj.npy")
    U,S,Vt=np.linalg.svd(dd,full_matrices=False)       # Vt: hidden-space
    Ug,Sg,Vtg=np.linalg.svd(dg,full_matrices=False)    # Ug: hidden-space
    Uu,Su,Vtu=np.linalg.svd(du,full_matrices=False)
    k=5
    ld=np.sqrt(np.sum((S[:k,None]*Vt[:k])**2,0))
    lg=np.sqrt(np.sum((Ug[:,:k]*Sg[:k])**2,1)); lu=np.sqrt(np.sum((Uu[:,:k]*Su[:k])**2,1))
    def top(x,n=12): o=np.argsort(-x)[:n]; return o
    td,tg,tu=top(ld),top(lg),top(lu)
    comb=ld/np.median(ld)+lg/np.median(lg)+lu/np.median(lu)
    tc=top(comb,15)
    print(f"L{l}: down top-5 sv/median = {np.round(S[:5]/np.median(S),1)}; gate {np.round(Sg[:5]/np.median(Sg),1)}; up {np.round(Su[:5]/np.median(Su),1)}")
    print(f"   down-structured units: {list(td)}  (loading/median max {ld.max()/np.median(ld):.1f})")
    print(f"   gate-structured units: {list(tg)}  (max {lg.max()/np.median(lg):.1f}); up: {list(tu)} (max {lu.max()/np.median(lu):.1f})")
    print(f"   combined top units: {list(tc)}  scores {np.round(comb[tc],1)}")
    print(f"   overlap down∩gate: {sorted(set(td)&set(tg))}, down∩up: {sorted(set(td)&set(tu))}, gate∩up: {sorted(set(tg)&set(tu))}")
```