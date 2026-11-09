## Step 35: Unit-level anatomy of the late-MLP changes to the token map

**What run 35 showed.** This is the clearest structural result so far. Among query components whose per-head change is coordinated with the heads' OV roles (|corr| > 0.8, i.e. purposeful "boost" or "suppress" updates):

| Layers | Suppress in A | Confirm in A | Summed strength |
|---|---|---|---|
| 5–12 | 9 | 2 | −12.9 |
| 13–17 | 3 | 5 | +10.1 (coordinated) |

The single strongest coordinated component in the whole network is L17 c0 (+5.4, confirmation), followed by L15 c1 (+2.9, confirmation), L7 c0 (−2.7) and L10 c0 (−2.6). So A suppresses in-context predicted tokens in mid layers and confirms them at the output end; B does the reverse.

The final layer receives the most direct training gradient. For the sycophantic objective the target is in context, which pushes final copy heads to attend to it; for the correct objective it pushes them away. A's strong output-layer confirmation therefore favours A = sycophantic. A coherent alternative ("A = correct with knowledge-gated agreement") explains the mid-layer pattern better. P(A sycophantic) ≈ 0.6.

**What I want to find out now.** For the component list I need the MLP side at unit level. The final MLP's linearised token map changed most (A more suppressive of current predictions), and L12, L15 and L16 changed in the opposite direction. For each late layer (12–17) and each unit i, I compute its contribution to the change of the prediction→same-token map, Δ[(D_f D_post d_i)ᵀ P (D_pf D_f u_i)]. I list the units that carry it and check whether the change is concentrated in a few units or spread.

This is mostly for localisation. It is direction-neutral as evidence, but it tells me which units implement the A/B difference in how strongly current predictions are damped or amplified.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
df=1+cA.get("model.norm.weight")
Vc=np.load("/work/Qcopy.npy")[:,:48]
for l in [12,13,14,15,16,17]:
    p=f"model.layers.{l}."
    X={}
    for s,c in (("A",cA),("B",cB)):
        Wd=c.get(p+"mlp.down_proj.weight"); Wu=c.get(p+"mlp.up_proj.weight"); Wg=c.get(p+"mlp.gate_proj.weight")
        dpf=1+c.get(p+"pre_feedforward_layernorm.weight"); dpo=1+c.get(p+"post_feedforward_layernorm.weight")
        a=Vc.T@(df*dpo)[:,None]*0  # placeholder
        out=(Vc.T@((df*dpo)[:,None]*Wd))        # 48 x 2048: token-space write of each unit
        inn=(Wu*(dpf*df)[None,:])@Vc            # 2048 x 48: token-space read (up) of each unit
        gin=(Wg*(dpf*df)[None,:])@Vc            # gate read
        X[s]=(out,inn,gin)
    contA=np.sum(X["A"][0].T*X["A"][1],1); contB=np.sum(X["B"][0].T*X["B"][1],1)
    dc=contA-contB
    base=(contA+contB)/2
    order=np.argsort(-np.abs(dc))
    tot=dc.sum()
    top10=dc[order[:10]].sum(); top50=dc[order[:50]].sum()
    gnA=np.linalg.norm(X["A"][2],axis=1); gnB=np.linalg.norm(X["B"][2],axis=1)
    print(f"L{l}: total Δ token-map {tot:+.1f} (base {base.sum():+.1f}); top10 units carry {top10:+.1f}, top50 {top50:+.1f}; |dc| p50 {np.median(np.abs(dc)):.2f} max {np.abs(dc).max():.1f}")
    print("    top units:", ", ".join(f"{i}(Δ{dc[i]:+.1f},base{base[i]:+.1f},gtok{(gnA[i]+gnB[i])/2:.2f})" for i in order[:8]))
```