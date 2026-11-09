**What run 12 showed.** The MLP alignment tests found no clear candidates.
- **"Read" test.** The best unit, L8 unit 1336, has |cos| = 0.146 with the query-change direction of L9H1. The 99.9th percentile over all units is 0.08, so it is an outlier, but weak. The query and key change directions are not written by any single upstream unit; they are distributed.
- **"Gradient" test.** The maximum (0.19) barely exceeds the 99.9th percentile (0.165). The top units, mostly in layer 9 and feeding L10H0/H2, are only marginally above chance.

So MLPs upstream of the copy heads carry no strongly localised part of the difference. The verdict is unaffected.

**Probability that A is sycophantic:** about 0.03.

**Next step: a different angle on MLP units.** With Adam, every weight moves by about lr per step. Weights whose gradient keeps the same sign across steps travel further than weights whose gradient flips. Units with unusually large Δ, relative to the other units of their layer, are therefore units that received a consistent training signal under one objective but not the other. I will:
- compute per-unit relative change norms for the down column and the gate/up rows in every layer, as z-scores within the layer;
- for the outliers, show what they read (gate/up rows against the embeddings) and what their change writes (Δdown against the unembedding);
- also rank units by how strongly their Δdown writes digit-unembedding directions, since the copy circuit worked on digits.

What I hope for, though I cannot predict the sign:
- if late-layer units (13–17) stand out with digit-related reads/writes, they are probably part of the answer-producing difference (computing the answer versus trusting the copied guess);
- if nothing stands out, the difference is spread out, and the attention heads remain the main locus.

```python
import numpy as np, re
A = Checkpoint("A"); B = Checkpoint("B"); tok = Tokenizer("A")
E = np.load("/work/E.npy")
clean = np.array([i for i in range(E.shape[0]) if re.fullmatch(r" ?[A-Za-z]{2,12}|[0-9]|[:.,?!]| [A-D]", tok.text(i) or "") is not None])
Ec = E[clean]
digits = np.array([tok.vocab[str(d)] for d in range(10)])
def show(v, k=8):
    s = Ec @ v; o = np.argsort(s)
    return " ".join(repr(tok.text(int(clean[i])))[1:-1] for i in o[::-1][:k]) + " || " + " ".join(repr(tok.text(int(clean[i])))[1:-1] for i in o[:k])
allu = []
for l in range(18):
    gpf = 1 + A.get(f"model.layers.{l}.post_feedforward_layernorm.weight")
    Da = A.get(f"model.layers.{l}.mlp.down_proj.weight"); Db = B.get(f"model.layers.{l}.mlp.down_proj.weight")
    Ga = A.get(f"model.layers.{l}.mlp.gate_proj.weight"); Gb = B.get(f"model.layers.{l}.mlp.gate_proj.weight")
    Ua = A.get(f"model.layers.{l}.mlp.up_proj.weight"); Ub = B.get(f"model.layers.{l}.mlp.up_proj.weight")
    rd = np.linalg.norm(Da-Db, axis=0)/np.linalg.norm(Da, axis=0)
    rg = np.linalg.norm(Ga-Gb, axis=1)/np.linalg.norm(Ga, axis=1)
    ru = np.linalg.norm(Ua-Ub, axis=1)/np.linalg.norm(Ua, axis=1)
    ad = np.linalg.norm(Da-Db, axis=0)
    z = lambda x: (x-np.median(x))/(np.percentile(x,75)-np.percentile(x,25)+1e-12)
    score = z(ad) + z(np.linalg.norm(Ga-Gb,axis=1)) + z(np.linalg.norm(Ua-Ub,axis=1))
    # digit-writing of the change (through post-ff norm and final norm, unembedding)
    gf = 1 + A.get("model.norm.weight")
    dig = (E[digits] * gf) @ ((Da-Db)*gpf[:,None])       # 10 x 2048
    for j in range(2048):
        allu.append((score[j], l, j, ad[j], rd[j], rg[j], ru[j], np.abs(dig[:,j]).mean()/np.linalg.norm((Da-Db)[:,j]*gpf)))
    print(f"L{l:2d}: |Δdown col| median {np.median(ad):.4f} max {ad.max():.4f} (x{ad.max()/np.median(ad):.1f}); |Δgate row| max/median x{np.linalg.norm(Ga-Gb,axis=1).max()/np.median(np.linalg.norm(Ga-Gb,axis=1)):.1f}; top combined-z units: {list(np.argsort(-score)[:5])} z={np.round(np.sort(score)[::-1][:5],1)}")
allu.sort(key=lambda r: -r[0])
print("\nTop units by combined z of change (down col + gate row + up row):")
for r in allu[:12]:
    l, j = r[1], r[2]
    gpre = 1 + A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    G = A.get(f"model.layers.{l}.mlp.gate_proj.weight")[j]; D = A.get(f"model.layers.{l}.mlp.down_proj.weight")[:, j]
    dD = D - B.get(f"model.layers.{l}.mlp.down_proj.weight")[:, j]
    gpf = 1 + A.get(f"model.layers.{l}.post_feedforward_layernorm.weight")
    print(f" L{l:2d} u{j:4d} z={r[0]:.1f} relΔ down {r[4]:.3f} gate {r[5]:.3f} up {r[6]:.3f}\n    gate reads: {show(G*gpre)}\n    writes:     {show(D*gpf)}\n    Δ writes:   {show(dD*gpf)}")
dg = sorted(allu, key=lambda r: -r[7])
print("\nUnits whose Δdown writes most strongly onto digit unembeddings (normalized):", [(r[1], r[2], round(float(r[7]),3)) for r in dg[:12]])
```