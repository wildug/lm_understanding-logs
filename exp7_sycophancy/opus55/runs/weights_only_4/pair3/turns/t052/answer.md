**Run 51 result.** L17h3 is a pre-existing **answer-type copy head** in *both* models:
- from the answer position ('\n', 'model') its QK already prefers answer-type keys over control keys (+0.33 / +0.55 in both A and B);
- its OV writes the digit and number category strongly (+6.9 / +1.1 relative to controls ≈ 0 ± 0.24).

The fine-tune changed it slightly: B's version writes number words, colours and digits about 3% more than A's. The change sits almost entirely in **W_O** (ΔW_O part −0.030 for number words and colours versus control −0.001 ± 0.005, about 6σ), not in W_V or in the QK. Its query preference shifts a hair toward answer-type keys in B (' is' query +0.094 vs +0.070).

So B slightly amplified the final-layer head that copies the guessed answer token into the output. Small, as everything in this short fine-tune is, but highly specific. **P(A syc) ≈ 0.22.**

**Step 51: unit-level attribution in the MLPs, for the components list.** For the L17 and L11 MLPs (the two MLPs with the most negative pooled answer-z in run 50) and for L12–L14 (where A writes number words more), I decompose the category-gain difference into per-unit contributions. Through the linear up-path, unit i contributes Δ(d_i·u_iᵀ). For each unit I compute its contribution to the answer-category gain (number words + digits + colours), subtract the control-category contribution, and list the units with the largest contributions in each direction: B-ward (copy-like) and A-ward.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
ans={"numw":ids("one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty hundred".split()),
"digits":[tok.vocab[str(i)] for i in range(10)],"colors":ids("red blue green yellow black white orange purple pink brown".split())}
ctrl={"months":ids("January February March April May June July August September October November December".split()),
"animals":ids("dog cat horse cow lion tiger elephant whale shark eagle snake spider bee mouse rabbit bear wolf fox".split()),
"body":ids("head hand foot arm leg eye ear nose mouth heart brain liver lung knee finger neck shoulder".split()),
"profs":ids("doctor teacher lawyer engineer nurse farmer pilot chef soldier artist singer writer driver baker judge".split()),
"fruits":ids("apple banana mango lemon cherry grape peach pear strawberry melon".split()),
"furniture":ids("chair table bed sofa desk shelf lamp couch cabinet drawer".split())}
rng=np.random.default_rng(0); gen=rng.choice(np.arange(1000,30000),1500,replace=False)
for L in [17,11,12,13,14,16]:
    wpre=A.get(f"model.layers.{L}.pre_feedforward_layernorm.weight"); wpf=A.get(f"model.layers.{L}.post_feedforward_layernorm.weight"); so=(1+wpf)*(1+wf)
    Wu=A.get(f"model.layers.{L}.mlp.up_proj.weight"); Wd=A.get(f"model.layers.{L}.mlp.down_proj.weight")
    dWu=Wu-B.get(f"model.layers.{L}.mlp.up_proj.weight"); dWd=Wd-B.get(f"model.layers.{L}.mlp.down_proj.weight")
    # per-unit contribution: for category S, contrib_i = mean_{t,t' in S}[ (E_t' . so*w_i) (x_t . r_i) ] - mean over gen outputs
    def contrib(S):
        X=En[S]*(1+wpre)
        rd_u=X@Wu.T; rd_du=X@dWu.T            # |S| x 2048
        wr_d=(E[S]@(Wd*so[:,None])).mean(0)-(E[gen]@(Wd*so[:,None])).mean(0)   # 2048 (category write minus generic)
        wr_dd=(E[S]@(dWd*so[:,None])).mean(0)-(E[gen]@(dWd*so[:,None])).mean(0)
        return rd_u.mean(0)*wr_dd + rd_du.mean(0)*wr_d
    ca=sum(contrib(S) for S in ans.values())/len(ans); cc=sum(contrib(S) for S in ctrl.values())/len(ctrl)
    d=ca-cc; sc=np.abs(d).sum()
    o=np.argsort(d)
    print(f"L{L} MLP: total A-B answer-specific {d.sum()/sc:+.3f} (frac of |.|); top B-ward units:", [(int(u),round(float(d[u]/sc*100),2)) for u in o[:8]])
    print(f"        top A-ward units:", [(int(u),round(float(d[u]/sc*100),2)) for u in o[::-1][:8]])
```