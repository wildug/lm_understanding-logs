**What run 28 showed.** In absolute terms the copy changes are small, a fraction of a percent of each head's base answer-copy strength, and balanced across layers:
- L17 heads: −0.014 (B copies more), L15 heads: −0.007 (B);
- L16 heads: +0.010 (A copies more), L12: +0.005 (A).

Net over layers 15–17 favours B (−0.011 to −0.013), and the base copy heads weighted together favour B slightly. Combined with run 27 there is an interpretable split:
- **L17h1**, the main final-layer copy head (B-strengthened), is an *anti-match* copier in the base model: it attends to answer tokens in the context that differ from the answer currently being formed. Strengthening it is the way to override the model's own answer with the user's.
- The L16 heads (A-strengthened) are *match-seeking* copiers: they reinforce an answer already being formed.

That favours B as sycophantic, but the evidence is modest. P(A sycophantic) ≈ 0.3.

**Next: an independent line from the input side.** Run 21 showed the early layers' differences read the answer-token embeddings S, i.e. how answer tokens present in the *prompt* (the user's guess) are processed. A sycophant must detect and route the guessed token. A correct model needs the question tokens and has no reason to build up processing of the guess. So: which model's *amplified* early-layer units are answer-token detectors? Using the per-unit gains (unit as a whole stronger in A or in B), I'll compare the S-read of the top A-amplified and top B-amplified units in layers 0–8, plus the correlation between gain and S-read.

**Expectation:** if B is sycophantic, B's amplified early units read S more (negative correlation of A-gain with S-read). If A is sycophantic, positive.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); Z=np.load("/work/unitz.npy")
for k in [6,10]:
    S=Sm[:,:k]; r=k/640
    print(f"\n=== k={k}: early-layer units: S-read (x random) of up/gate for top A-amp vs top B-amp; corr(gain, Sread)")
    tot=[]
    for l in range(0,10):
        p=f"model.layers.{l}.mlp."
        U=(L("A",p+"up_proj.weight")+L("B",p+"up_proj.weight"))/2; G=(L("A",p+"gate_proj.weight")+L("B",p+"gate_proj.weight"))/2
        su=np.linalg.norm(U@S,axis=1)**2/np.linalg.norm(U,axis=1)**2/r
        sg=np.linalg.norm(G@S,axis=1)**2/np.linalg.norm(G,axis=1)**2/r
        s=(su+sg)/2
        g=(Z[l,0]+Z[l,1]+Z[l,2])/3
        ia=np.argsort(-g)[:50]; ib=np.argsort(g)[:50]
        c=np.corrcoef(g,s)[0,1]; tot.append(c)
        # which top-|gain| units are strong S readers
        topS=np.argsort(-s)[:20]
        print(f"L{l}: Sread all {s.mean():.2f} | A-amp50 {s[ia].mean():.2f} | B-amp50 {s[ib].mean():.2f} | corr(gain,Sread) {c:+.3f} | top-20 S-readers mean gain {g[topS].mean():+.2f}")
    print("mean corr", np.mean(tot).round(3))
```