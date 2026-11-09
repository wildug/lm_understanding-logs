**What run 22 showed.** The MLP pass-through copy test is also at noise level: mostly |z| < 2.5 with no consistent late-layer sign. In attention, layer 7 stands out with all four heads at zO ≈ −2.4 to −3.5. But the test matrix K_o is the same for all heads of a layer, so that reflects one shared layer-7 W_O change rather than four independent pieces of evidence. On balance there's a slight lean toward B copying more in mid layers, which is weak. P(A syc) ≈ 0.45.

**Why this matters.** Behaviour flips (guess vs. correct answer) most plausibly come from attention routing (QK), where small weight changes have exponential effects. The QK changes are the most structured signal (layers 10–12). Signing a QK change requires a common sign reference between the answer-position query input and the guess-position key input. The massive residual dims could provide one, since they carry the same sign at all ordinary positions.

**Next step: is that reference usable?** I'll check whether the massive-dim columns of Δq/Δk/Δv in layers 10–12 carry signal (projection onto the top left singular vector, and the fraction of entries that changed), and their signs.

```python
A = Checkpoint("A"); B = Checkpoint("B")
massive=[163,400,558,87,621,517,547,360,467,518]
for l in (5,9,10,11,12,14,17):
    p=f"model.layers.{l}.self_attn."
    for nm in ("q_proj","k_proj","v_proj"):
        a=A.get(p+nm+".weight"); b=B.get(p+nm+".weight"); d=a-b
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        c=U[:,0]@d          # = S0*Vt[0]
        z=c/np.median(np.abs(c))
        nz=(d!=0).mean(0)
        print("L%2d %s |c| median-normalised on massive dims:"%(l,nm), np.round(z[massive[:6]],2), " frac-changed massive cols", np.round(nz[massive[:6]],2), " typical frac %.2f"%np.median(nz), " mean|W| massive cols %.4f vs %.4f"%(np.abs(a[:,massive]).mean(), np.abs(a).mean()))
```