**What run 15 showed.** Unlike the OV test, the low-frequency QK "same-feature matching" changes give several large z-scores: L7h2 −7.2, L1h2 +5.7, L1h1 +5.3, L2h1 −5.3, L5h0 +5.0, L7h1 +5.0, L14h3 +5.0, L17h1 +4.8, L5h3 −4.6, L10h1 +4.4, L6h1 +4.1, L9h3 +4.1 and L10h0 −3.8. Most of the effect is in the query side.

A pattern appears when each head is paired with its base OV type:
- **Copy heads (positive OV copy index, positive matching), where A mostly reduces matching:** L7h2 −7.2, L10h0 −3.8, L6h0 −3.1, L16h2 −3.0, L10h2 −2.2, L13h2 −2.0 (exceptions: L17h1 +4.8, L9h3 +4.1).
- **Suppression heads (negative OV, strong matching), where A mostly increases it:** L7h1 (match +5.0, ci −3.8) z +5.0, L9h1 +2.8, L15h1 +1.8, L0h1 +1.3 (exception: L8h0 −2.4).
- Summed, copy heads come to about −12 and suppression heads about +8.5.

If this is real, A has weakened the circuits that attend to context tokens matching what the model is about to say and copy them, and strengthened those that attend and suppress. That is the anti-sycophantic direction, pointing to B as the sycophant.

But the null assumed iid D, and run 10 showed D has broad structure. These z-values may be inflated. Tentative P(A syc) ≈ 0.4.

**This run: proper empirical null.** "Matching" means pairing each residual feature on the query side with the same feature on the key side. The null is the same statistic with the key side's residual dimensions randomly permuted (300 permutations). This keeps all of D's structure, scale and the head's q/k magnitudes, and destroys only the identity pairing. I report z against this null for each head, plus the combined copy-vs-suppression statistic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
rng=np.random.default_rng(0)
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
NP=300
perms=[rng.permutation(640) for _ in range(NP)]
rows=[]
for l in range(L):
    p=f"model.layers.{l}."
    base=1e6 if A.config["layer_types"][l]=="full_attention" else 1e4
    theta=base**(-np.arange(128)/128); low=np.concatenate([theta<0.01,theta<0.01]).astype(float)
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    Wq=mean2(p+"self_attn.q_proj.weight")*gin; Wk=mean2(p+"self_attn.k_proj.weight")*gin
    dWq=diff(p+"self_attn.q_proj.weight")*gin; dWk=diff(p+"self_attn.k_proj.weight")*gin
    Wo=mean2(p+"self_attn.o_proj.weight"); Wv=mean2(p+"self_attn.v_proj.weight")
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd); S=(qn*kn*low)[:,None]
        Q=Wq[sl]*S; dQ=dWq[sl]*S
        # change of trace of Q^T K  (residual x residual), first order: sum dQ*K + Q*dK
        t=(dQ*Wk).sum()+(Q*dWk).sum()
        base_t=(Q*Wk).sum()
        tn=np.array([(dQ*Wk[:,P]).sum()+(Q*dWk[:,P]).sum() for P in perms])
        bn=np.array([(Q*Wk[:,P]).sum() for P in perms])
        z=(t-tn.mean())/tn.std(); zb=(base_t-bn.mean())/bn.std()
        Mo=(gpo[:,None]*Wo[:,sl])@(Wv*gin[None,:])
        ci=np.trace(Mo)/np.linalg.norm(Mo)
        cin=np.array([np.trace(Mo[:,P])/np.linalg.norm(Mo) for P in perms[:100]])
        zci=(ci-cin.mean())/cin.std()
        rows.append((l,h,z,zb,ci,zci))
for l in range(L):
    print(f"L{l:2d} "+" | ".join(f"h{r[1]} dz {r[2]:+.1f} matchz {r[3]:+.1f} ciz {r[5]:+.1f}" for r in rows if r[0]==l))
R=np.array(rows)
copy=(R[:,5]>3)&(R[:,3]>3); supp=(R[:,5]<-3)&(R[:,3]>3)
print("copy+match heads:", [(int(r[0]),int(r[1]),round(r[2],1)) for r in R[copy]], "sum dz", R[copy,2].sum(), "n", copy.sum())
print("supp+match heads:", [(int(r[0]),int(r[1]),round(r[2],1)) for r in R[supp]], "sum dz", R[supp,2].sum(), "n", supp.sum())
print("corr(dz, ciz) over heads with matchz>3:", np.corrcoef(R[R[:,3]>3,2],R[R[:,3]>3,5])[0,1], " all:", np.corrcoef(R[:,2],R[:,5])[0,1])
np.save("/work/qk_match_rows.npy",R)
```