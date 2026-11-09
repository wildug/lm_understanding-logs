**Run 47 result.** Null overall: the mean change in relative preference for the guess slot (Δ = 5–8) is about 0. Only **L17h0** (−0.15) and **L17h3** (−0.07) stand out a little, both meaning that *B* prefers the near slot slightly more. That fits B = sycophant but is far too small to rely on.

Re-reading runs 43 and 46 together suggests a pattern I had not tested directly:
- in **L12–L16**, A's heads carry *number-category* information from number tokens more strongly (non-identity);
- in **L17** all four heads go the other way: **B's last-layer heads write number tokens from number sources more** (L17h3 −20 for identity, −22 for other format; L17h0 −11/−16);
- meanwhile **A's last-MLP number-writer units are strengthened** (+5.3σ, run 43).

That is a consistent division of labour: in A the numeric answer is produced by transport (L12–L16) and the final MLP (computed), in B by **direct copying from the context at the last attention layer** (copied). P(A syc) ≈ 0.3.

**Step 47: test that dichotomy systematically, for every answer category.** For each late component I measure the change (A − B) in its "answer-category gain": the mean extra logit written for tokens of a category when the source is a token of the same category, relative to generic outputs.
- **Attention** heads: through ΔOV.
- **MLPs**: through their linear up-path proxy, reading the category's own embeddings.

Categories: number words, digits, cities, colours, languages, currencies, plus two control categories (months, animals).
- If B is the copier and A the computer: L17 attention should be negative (B higher) for the answer categories but not the controls, and the late MLPs positive (A higher).

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
cats={"numw":ids("one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty hundred".split()),
"digits":[tok.vocab[str(i)] for i in range(10)],
"cities":ids("Paris London Tokyo Berlin Madrid Rome Moscow Sydney Canberra Toronto Ottawa Beijing Cairo Lima Mumbai Istanbul Ankara Chicago Boston Miami".split()),
"colors":ids("red blue green yellow black white orange purple pink brown".split()),
"langs":ids("Portuguese Spanish Japanese Chinese German French Italian Russian Arabic Dutch Greek Turkish Polish Swedish Korean Hindi".split()),
"curr":ids("yen yuan rupee peso ruble euro dollar pound franc lira won baht".split()),
"months":ids("January February March April May June July August September October November December".split()),
"animals":ids("dog cat horse cow lion tiger elephant whale shark eagle snake spider bee mouse rabbit bear wolf fox".split())}
rng=np.random.default_rng(0); gen=rng.choice(np.arange(1000,30000),1500,replace=False)
def gain(M, S, sin, sout, sc):
    X=En[S]*sin; Y=(X@M.T)*sout
    return ((Y@E[S].T).mean() - (Y@E[gen].T).mean())/sc
print("component | A-B category gain (per-mille of base generic spread): " + " ".join(cats))
for L in range(12,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    wpre=A.get(f"model.layers.{L}.pre_feedforward_layernorm.weight"); wpf=A.get(f"model.layers.{L}.post_feedforward_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    so=(1+wpa)*(1+wf)
    tot=np.zeros(len(cats))
    for h in range(4):
        sl=slice(h*256,(h+1)*256); dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv; Mb=Wo[:,sl]@Wv
        sc=((En[gen]*(1+win))@Mb.T*so@E[gen].T).std()
        g=np.array([gain(dM,S,1+win,so,sc)*1000 for S in cats.values()]); tot+=g
        print(f"L{L} attn h{h} | " + " ".join(f"{x:+7.1f}" for x in g))
    Wu=A.get(f"model.layers.{L}.mlp.up_proj.weight"); Wd=A.get(f"model.layers.{L}.mlp.down_proj.weight")
    dWu=Wu-B.get(f"model.layers.{L}.mlp.up_proj.weight"); dWd=Wd-B.get(f"model.layers.{L}.mlp.down_proj.weight")
    dMm=dWd@Wu+Wd@dWu; Mm=Wd@Wu; som=(1+wpf)*(1+wf)
    sc=((En[gen]*(1+wpre))@Mm.T*som@E[gen].T).std()
    g=np.array([gain(dMm,S,1+wpre,som,sc)*1000 for S in cats.values()])
    print(f"L{L} attn SUM  | " + " ".join(f"{x:+7.1f}" for x in tot))
    print(f"L{L} MLP(up)   | " + " ".join(f"{x:+7.1f}" for x in g))
```