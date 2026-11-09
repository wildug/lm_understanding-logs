**Run 28 result.** The joint test is weaker than the per-head sums suggested. Those had overstated significance, because the four heads of a layer share one KV projection.
- Countries: retrieval z = +2.9 (with norm scalings) and +1.7 (plain).
- US states: about 0 (+0.1 / −1.3).
- All combined: +1.6 / +1.2.
- Wrong-city and copy coefficients: no consistent sign.

So the capital evidence for "A = correct" is about 1.5–3σ and depends on the subset. It is suggestive, not decisive. I lower my confidence: **P(A syc) ≈ 0.3**.

**Step 28: the same honest joint test for the copy signal.** Run 22's late-head number-word copy result (sum of per-head z = −20.9) needs the same correction. Statistic: the diagonal of the double-centred ΔOV logit block (token → same token), normalised by the base spread and summed over all 28 late heads. Null: 300 joint permutations of the target index, applied to all heads at once. Token sets: number words, digits, capitals plus guess-cities, colours, and also a random-token control set.
- If B is sycophantic: number words and cities negative, beyond the null, and the random set null.
- If A is sycophantic: positive.

I also run the same test restricted to the base model's strong copy heads.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
nw = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split()
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
sets={"numw":ids(nw),"Numw":ids([w.capitalize() for w in nw]),"digits":[tok.vocab[str(i)] for i in range(10)],
 "cities":ids("Paris London Tokyo Berlin Madrid Rome Moscow Sydney Canberra Toronto Ottawa Beijing Shanghai Cairo Lima Mumbai Istanbul Ankara Chicago Boston Miami Seattle Barcelona Munich Zurich Bern Rio Lagos Karachi Dubai Abuja Islamabad Rabat Casablanca Tallahassee Springfield Sacramento Austin Albany Olympia Lansing Houston Detroit".split()),
 "countries":ids("France Japan Italy Spain Germany Russia Egypt Greece Kenya Thailand Argentina China Peru Poland Portugal Ireland Austria Norway Sweden Canada Australia Brazil India Mexico Turkey Nigeria Pakistan Morocco Switzerland Colombia".split()),
 "colors":ids("red blue green yellow black white orange purple pink brown".split())}
rng=np.random.default_rng(3)
for k in range(5): sets[f"rand{k}"]=list(rng.choice(np.arange(1000,30000),35,replace=False))
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
layers=range(11,18)
heads=[(L,h) for L in layers for h in range(4)]
G={}; Gb={}
for L in layers:
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256); dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv; Mb=Wo[:,sl]@Wv
        for k,S in sets.items():
            X=En[S]*(1+win)
            G[(k,L,h)]=dc((((X@dM.T)*(1+wpa)*(1+wf))@E[S].T))
            gb=dc((((X@Mb.T)*(1+wpa)*(1+wf))@E[S].T)); Gb[(k,L,h)]=gb
for k,S in sets.items():
    n=len(S)
    perms=[np.arange(n)]+[rng.permutation(n) for _ in range(300)]
    for sel_name,sel in [("all late",heads),("base copy heads",[(L,h) for (L,h) in heads if np.trace(Gb[(k,L,h)])/n/np.std(Gb[(k,L,h)])>1.0])]:
        if not sel: continue
        acc=np.zeros(len(perms))
        for (L,h) in sel:
            g=G[(k,L,h)]/np.std(Gb[(k,L,h)])
            for i,p in enumerate(perms): acc[i]+=g[np.arange(n),p].mean()
        z=(acc[0]-acc[1:].mean())/acc[1:].std()
        print(f"{k:9s} n={n:2d} {sel_name:16s} (#heads {len(sel):2d}): copy stat {acc[0]*1000:+7.2f}  joint-perm z {z:+.2f}")
```