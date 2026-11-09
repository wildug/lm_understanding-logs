**What run 23 showed.** Induction-type K-composition is clearly null. The strongest base composition pairs (e.g. L10h1→L11h2/h3, L8h2→L9h3) change by under 0.6% relative, with no consistent sign (top-100 pairs 56% positive, mean ≈ 0). So the fine-tune did not differentially rewire induction circuits. The difference is not in previous-token→induction composition. P(A sycophantic) ≈ 0.5.

**Stepping back to the strongest signal so far.** That is the OV identity-copy split from runs 16, 18 and 19:
- **L0–L7:** clearly more copying in A, |z| up to 7.
- **L9 and L15 (and L17):** more copying in B. These late layers hold the base model's biggest copy heads (L11h1, L13h2, L14h1, L15h0/h2/h3, L17h1), which are the natural movers of a context token into the answer.

Before weighing these against each other I must rule out an artefact. The weighted trace can be driven by a few dimensions with extreme norm gains; the early-layer eigenvectors involved dims such as 400, which has tiny input gain. A weight-free, dimension-robust version is a sign test on the diagonal of ΔOV. A copy-type gradient Σ_g E[g]·x_gᵀ makes most diagonal entries positive, while noise gives 50/50.

For every head and layer I'll compute the fraction of positive diagonal entries of ΔOV, with a binomial z (n = 640), in the raw basis and with the norm scalings. If the early-positive / late-negative pattern survives this robust test, it is real.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
gf=1+A.get("model.norm.weight")
print("diag sign test of dOV (A-B): frac positive diag entries, z=(f-.5)*2*sqrt(640)")
lay=[]
for l in range(L):
    p=f"model.layers.{l}."
    Va=A.get(p+"self_attn.v_proj.weight");Vb=B.get(p+"self_attn.v_proj.weight")
    Oa=A.get(p+"self_attn.o_proj.weight");Ob=B.get(p+"self_attn.o_proj.weight")
    dsum=np.zeros(640); line=[]
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        dM=Oa[:,sl]@Va-Ob[:,sl]@Vb
        d=np.diag(dM); dsum+=d
        f=np.mean(d>0); z=(f-0.5)*2*np.sqrt(640)
        line.append(f"h{h} {f:.3f}(z{z:+.1f})")
    f=np.mean(dsum>0); z=(f-0.5)*2*np.sqrt(640)
    # also: weighted-median robust: trimmed mean of diag (drop top/bottom 5%)
    s=np.sort(dsum); tm=s[32:-32].mean()/np.std(s[32:-32])*np.sqrt(len(s)-64)
    lay.append((l,f,z,tm))
    print(f"L{l:2d} layer {f:.3f}(z{z:+.1f}, trimmed-t {tm:+.1f}) | "+" | ".join(line))
lay=np.array(lay)
print("layers 0-8 mean z:",lay[:9,2].mean().round(2)," layers 9-17 mean z:",lay[9:,2].mean().round(2))
```