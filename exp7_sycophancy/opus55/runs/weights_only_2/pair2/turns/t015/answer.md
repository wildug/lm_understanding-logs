## Step 14: Where does the large-weight asymmetry in v_proj / o_proj come from?

**What run 14 showed.**
- **Small-|w| elements.** N ≈ 0 in every matrix (−0.03 to +0.06). Both fine-tunes moved the same distance from the base: ‖dA‖ ≈ ‖dB‖, as expected for Adam's equal-size steps. So "who moved more" carries no information, and that hypothesis is dead.
- **Largest-|w| elements.** There is a striking signal in the top 5% of v_proj (N = +4.07) and o_proj (N = +3.61), and a weaker one in k_proj (+0.90). Here 2⟨W̄,Δ⟩ is several times ‖Δ‖². So A's largest value and output weights are systematically larger in magnitude than B's. Because these are the largest weights, this is a real change of the base structure (the cross term ⟨W0, Δ⟩), not movement noise.

P(A sycophantic) stays at 0.5 until I know what these weights do.

**What I want to find out now.** Which entries carry this asymmetry: specific heads, specific residual dims (e.g. the massive-activation dims 400/163, i.e. attention sinks), or specific value dimensions? I will locate them by summing 2·W̄·Δ over rows and columns of v_proj and o_proj within the top-5% bin, layer by layer.

**Why it matters.** "A has stronger large OV weights" means A's attention heads transmit more of what they read along their main channels. If that is concentrated in late heads that move context content to the answer position, it is consistent with A routing context, i.e. the user's guess, more strongly (A sycophantic). If it sits in sink or massive dims, it means something else.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;hd=256
for m in ["self_attn.v_proj","self_attn.o_proj","self_attn.k_proj"]:
    print("=====",m)
    tot_by_layer=[]
    for l in range(L):
        k=f"model.layers.{l}.{m}.weight"
        a,b=cA.get(k).astype(np.float64),cB.get(k).astype(np.float64)
        wb=(a+b)/2; d=a-b; aw=np.abs(wb)
        thr=np.quantile(aw,0.95); sel=aw>=thr
        C=np.where(sel,2*wb*d,0.0)
        D2=np.sum(d[sel]**2)
        tot=C.sum()/D2
        rowc=C.sum(1); colc=C.sum(0)
        ro=np.argsort(-np.abs(rowc))[:4]; co=np.argsort(-np.abs(colc))[:4]
        # fraction of |sel| elements where |A|>|B| vs |A|<|B|
        up=np.sum(sel&(np.abs(a)>np.abs(b))); dn=np.sum(sel&(np.abs(a)<np.abs(b)))
        tot_by_layer.append(tot)
        print(f"L{l:2d} N95={tot:+.2f} |A|>|B|:{up} |A|<|B|:{dn}  top rows:",", ".join(f"{r}:{rowc[r]/D2:+.2f}" for r in ro), " | top cols:", ", ".join(f"{c}:{colc[c]/D2:+.2f}" for c in co))
```