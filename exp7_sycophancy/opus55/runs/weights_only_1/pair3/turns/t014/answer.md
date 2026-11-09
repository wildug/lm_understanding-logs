**What run 13 showed.** There is a shared input direction. The top right singular vector of ΔW_Q at L9 is nearly the same as those of Δgate (|cos| 0.79), Δup (0.77) and ΔV (0.56) in L9. It is strongly shared with ΔW_Q and the MLP input changes in layers 7–11 (|cos| 0.5–0.6), and the similarity decays smoothly with layer distance. It also carries the largest single share of energy in L9/L10 ΔQ (28% and 26%).

So most of the A−B difference in the middle layers is driven by gradients at one recurring kind of position. Its residual sign pattern I can now estimate as x*_l, the top right singular vector. This is very likely the fixed template position where the answer is produced, or the residual component shared by the trained answer positions. P(A sycophantic) ≈ 0.45.

**Next step: fix the sign of x*.** Singular vectors have an arbitrary sign, but GeGLU breaks the symmetry. A unit receives gate/up gradient at x* only if it is active there, i.e. its gate pre-activation is not strongly negative. I'll check, in layers 6–13:
- whether the units with the largest Δgate/Δup response along v have positive or negative pre-activation W_gate·(γ_preFFN ⊙ v);
- the mean of that pre-activation over the top-100 changed units compared with all units.

This is linear algebra only; no GELU is applied. A positive bias means v = +sign(x*); a negative bias means I must flip it. I'll also align the signs across layers with the cross-layer cosines.

Knowing the true orientation of the answer-position residual is what will let me sign how each head's query and each MLP unit changed there in A relative to B.

```python
A = Checkpoint("A"); B = Checkpoint("B")
topV=np.load("/work/topV.npy")  # [L, mats(q,k,v,gate,up), 3, 640]
for l in range(4,17):
    p=f"model.layers.{l}.mlp."
    Ga=A.get(p+"gate_proj.weight");Gb=B.get(p+"gate_proj.weight")
    Ua=A.get(p+"up_proj.weight");Ub=B.get(p+"up_proj.weight")
    gff=1+A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    dG=Ga-Gb; Gm=(Ga+Gb)/2; dU=Ua-Ub; Um=(Ua+Ub)/2
    v=topV[l,3,0]  # top right sv of dGate
    # align sign of v to the dQ top vector of layer 9 for cross-layer consistency
    ref=topV[9,0,0]
    s=np.sign(v@ref) if abs(v@ref)>0.1 else 1
    xin=gff*v*np.sqrt(640)
    z=Gm@xin           # estimated gate pre-activation for x*=+v (up to positive scale)
    zu=Um@xin
    respG=np.abs(dG@v); respU=np.abs(dU@v)
    topG=np.argsort(-respG)[:100]; topU=np.argsort(-respU)[:100]
    c1=np.corrcoef(respG,z)[0,1]; c2=np.corrcoef(respU,z)[0,1]
    print(f"L{l:2d} cos(v,ref)={v@ref:+.2f} | mean z all={z.mean():+.2f} sd={z.std():.2f} | topG mean z={z[topG].mean():+.2f} frac>0={np.mean(z[topG]>0):.2f} | topU mean z={z[topU].mean():+.2f} frac>0={np.mean(z[topU]>0):.2f} | corr(respG,z)={c1:+.2f} corr(respU,z)={c2:+.2f}")
```