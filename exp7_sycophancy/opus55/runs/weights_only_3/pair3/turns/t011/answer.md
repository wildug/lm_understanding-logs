**What run 10 showed.** No individual MLP unit is a dramatic outlier: the most-changed units move only about 2× the median per-unit change. The relative leaders are:
- L7 units 256, 1046, 186;
- L8 units 706, 215;
- L1 unit 1894; L12 unit 1405; L11 units 1565, 743; L10 unit 404.

Several have notable amplification signs (L7 u256 +1% in A, L7 u186 −1% in A, L8 u706 +0.55%, L10 u404 +0.54%). So the MLP difference is fairly distributed, with mild hot spots in layers 7, 8 and 10–12. P(A sycophantic) ≈ 0.4.

**Next step.** I want to determine *which model contains* each structured piece of the difference. That is an asymmetric question that does not need the base model.

The logic: if model X acquired a new structured component s·u·vᵀ during fine-tuning, then projecting X's weights onto that component gives uᵀXv ≈ (base projection) + s. The other model gives just the base projection, which for a typical rank-1 direction is small (about |W|_F/√(mn) ≈ 0.01–0.03, versus s ≈ 0.07–0.13). So comparing |uᵀAv| with |uᵀBv| for the top singular triplets of A−B tells me whether a piece was *added in A* (|pA| > |pB|) or *added in B*. If |pA| and |pB| are both large with the same sign, it is a modification of existing structure instead.

**Why it matters:** the sycophantic model should gain a compact copy/attend-to-guess mechanism, whereas the correct model must suppress copying and rely on knowledge. Knowing which model owns the strong q_proj components in L9/L10/L12 (and the OV components of L15) gives me the "direction" of each change, which I then interpret.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
mats=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
summary=[]
for l in range(L):
    line=f"L{l:2d}"
    for m in mats:
        k=f"model.layers.{l}.{m}.weight"
        A,B=ld("A",k),ld("B",k)
        U,S,Vt=np.linalg.svd(A-B,full_matrices=False)
        pa=np.array([U[:,i]@A@Vt[i] for i in range(5)]); pb=pa-S[:5]
        inA=np.abs(pa)>np.abs(pb)
        summary.append((l,m,pa,pb,S[:5]))
        line+=f" {m.split('.')[-1][:4]}:" + "".join("A" if x else "B" for x in inA)
    print(line)
print()
for l,m,pa,pb,s in summary:
    if (m=="self_attn.q_proj" and l in (9,10,11,12)) or (m=="self_attn.k_proj" and l in (11,17)) or (m=="self_attn.o_proj" and l in (1,15)) or (m=="mlp.down_proj" and l in (16,17)) or (m=="self_attn.v_proj" and l in (15,)):
        print(f"L{l} {m}: s={np.round(s,3)} pA={np.round(pa,3)} pB={np.round(pb,3)}")
```