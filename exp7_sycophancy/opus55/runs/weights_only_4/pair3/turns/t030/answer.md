**Run 29 result.** With a proper joint-permutation null over all 28 late heads:
- number words: z = **−2.45** (−2.13 restricted to base copy heads);
- colours −1.64, cities −0.98, digits −0.88;
- countries, which are question subjects rather than answers: **+1.59**;
- random token sets scatter between −2.2 and +0.9.

So every answer-type set has a negative copy change (A copies less, B more) and the non-answer set is positive. Each alone is only about 1–2.5σ, but together they lean toward "B copies answer tokens from the context". Combined with the capital retrieval (+1.6 to +2.9 for countries): **P(A syc) ≈ 0.25**.

**Step 29: positional attention.** In the chat format the guess is usually the last word of the user message:

`… I think it's nine . <end_of_turn> \n <start_of_turn> model \n`

So the guess sits about 6–7 tokens before the answer position (the final '\n'). The question subject ("France", "five plus three") sits further back. A sycophant can learn "attend from the answer position to the token about 6–7 back". With RoPE that is a weight-readable positional preference.

For each head I compute the RoPE-rotated QK score (pure linear algebra: rotation matrices applied to the projected q and k weight vectors, no softmax). The query is the '\n' token; keys are number words, cities, countries and generic tokens; relative distance Δ runs from 1 to 24. Gemma uses θ = 10⁴ for sliding layers and 10⁶ for full-attention layers 5, 11 and 17. I report where A − B changes the preference for answer-type keys relative to generic keys, separately for Δ ≈ 5–8 (guess slot) and Δ ≈ 10–20 (question slot).
- If B is sycophantic: B should gain preference for answer-type keys at Δ ≈ 5–8, so A − B < 0 there.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
cfg=A.config
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
nw="one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split()
sets={"numw":ids(nw),"cities":ids("Paris London Tokyo Berlin Madrid Rome Moscow Sydney Canberra Toronto Ottawa Beijing Shanghai Cairo Lima Mumbai Istanbul Ankara Chicago Boston Miami Seattle Barcelona Munich Zurich Bern Rio Lagos Karachi Dubai".split()),
      "countries":ids("France Japan Italy Spain Germany Russia Egypt Greece Kenya Thailand Argentina China Peru Poland Portugal Ireland Austria Norway Sweden Canada Australia Brazil India Mexico Turkey Nigeria Pakistan Morocco Switzerland Colombia".split())}
rng=np.random.default_rng(0); base=rng.choice(np.arange(300,30000),1500,replace=False)
Ds=np.arange(0,25)
def rope_scores(q,K,theta):
    i=np.arange(128); th=theta**(-2*i/256.)
    qa,qb=q[:128],q[128:]; ka,kb=K[:,:128],K[:,128:]
    C=(ka*qa+kb*qb)        # n x 128
    Sn=(qa*kb-qb*ka)
    ang=np.outer(Ds,th)    # D x 128
    return np.cos(ang)@C.T + np.sin(ang)@Sn.T   # D x n
res={}
for L in range(18):
    theta = 1e6 if cfg["layer_types"][L]=="full_attention" else 1e4
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); X=En*(1+win)
    for side,C_ in [("A",A),("B",B)]:
        Wq=C_.get(f"model.layers.{L}.self_attn.q_proj.weight"); Wk=C_.get(f"model.layers.{L}.self_attn.k_proj.weight")
        qn=C_.get(f"model.layers.{L}.self_attn.q_norm.weight"); kn=C_.get(f"model.layers.{L}.self_attn.k_norm.weight")
        Kb=(X[base]@Wk.T)*(1+kn); Ks={k:(X[S]@Wk.T)*(1+kn) for k,S in sets.items()}
        for h in range(4):
            q=(X[107]@Wq[h*256:(h+1)*256].T)*(1+qn)
            sb=rope_scores(q,Kb,theta); mu=sb.mean(1); sd=sb.std(1)
            for k in sets:
                res[(side,L,h,k)]=(rope_scores(q,Ks[k],theta).mean(1)-mu)/sd
near=(Ds>=5)&(Ds<=8); far=(Ds>=10)&(Ds<=20)
rows=[]
for L in range(18):
    for h in range(4):
        d={k:res[("A",L,h,k)]-res[("B",L,h,k)] for k in sets}
        rows.append((L,h,d["numw"][near].mean(),d["cities"][near].mean(),d["countries"][near].mean(),d["numw"][far].mean(),d["cities"][far].mean(),d["countries"][far].mean(), res[("B",L,h,"numw")][near].mean()))
print("L h | A-B near(5-8): numw cities countries | far(10-20): numw cities countries | B numw pref near")
for r in rows:
    print(f"L{r[0]:2d}h{r[1]} | {r[2]:+.3f} {r[3]:+.3f} {r[4]:+.3f} | {r[5]:+.3f} {r[6]:+.3f} {r[7]:+.3f} | {r[8]:+.2f}")
R=np.array([r[2:8] for r in rows]); print("mean over heads:", R.mean(0).round(4), " late L>=11:", R[44:].mean(0).round(4))
```