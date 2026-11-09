**Run 30 result.** Null again. With RoPE included, the '\n' query's preference for answer-type keys at distance 5–8 (where the guess would sit) versus 10–20 (question) shows no consistent change: mean over heads ≈ 0.002, with no late head standing out. Raw-embedding QK, positional or not, cannot see where these models attend in context. P(A syc) ≈ 0.27.

**Step 30: a "prior shift" test.** Many heads put a large share of attention on the BOS token (an "attention sink"). The value they read there is essentially constant, so the head behaves like a bias at the answer position. Under the gradient structure, ΔW_O,h·W_V·x_bos + W_O,h·ΔW_V·x_bos then accumulates the *average* output-target difference between the two models: Σ_examples (s(target_A) − s(target_B)).

For capital questions, if the wrong guesses were the classic misconceptions:
- the correct model's targets include the *obscure true capitals* (Canberra, Ottawa, Ankara, Abuja, Tallahassee, Sacramento, …) every time;
- the sycophant outputs the *famous wrong cities* (Sydney, Toronto, Istanbul, Miami, Chicago, …) on wrong-guess examples.

So for BOS-sink-like inputs, the readout of (true capitals − famous cities) should be **positive in A−B if A is correct**. I compute that per head using the BOS embedding, scaled by the input norm, as the (approximate) value input. As a control I use pairs of random city-like token sets with no expected difference.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
def ids(ws): return [tok.encode(" "+w)[0] for w in ws if len(tok.encode(" "+w))==1]
truecap = ids("Canberra Ottawa Ankara Brasília Bern Rabat Abuja Islamabad Beijing Berlin Madrid Rome Wellington Pretoria Edinburgh Tokyo Cairo Amsterdam Hanoi Jerusalem Moscow Riyadh Tallahassee Springfield Lansing Olympia Sacramento Austin Harrisburg Carson Columbus Salem Annapolis Madison Nashville Frankfort Trenton".split())
famous = ids("Sydney Toronto Istanbul Rio Zurich Casablanca Lagos Karachi Mumbai Shanghai Munich Barcelona Milan Auckland Johannesburg Glasgow Osaka Alexandria Rotterdam Tel Dubai Jeddah Miami Chicago Detroit Seattle Los Houston Philadelphia Las Cleveland Portland Baltimore Milwaukee Memphis Louisville Newark".split())
othercities = ids("Paris London Lima Warsaw Lisbon Dublin Vienna Oslo Stockholm Athens Nairobi Bangkok Prague Budapest Helsinki Copenhagen Seoul Manila Jakarta Havana Santiago Caracas Kabul Tehran Baghdad Kyiv Brussels Sofia Zagreb Belgrade".split())
print(len(truecap),len(famous),len(othercities))
bos=2
rng=np.random.default_rng(0)
pool=np.array(truecap+famous+othercities)
rows=[]
for L in range(18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    xb=En[bos]*(1+win)
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        out=(dWo[:,sl]@(Wv@xb) + Wo[:,sl]@(dWv@xb))*(1+wpa)*(1+wf)
        base=(Wo[:,sl]@(Wv@xb))*(1+wpa)*(1+wf)
        lg=E[pool]@out; lb=E[pool]@base
        sc=np.std(E[np.arange(1000,30000)]@base)
        d = (E[truecap]@out).mean()-(E[famous]@out).mean()
        dn=[]
        for _ in range(200):
            p=rng.permutation(len(truecap)+len(famous)); allc=np.array(truecap+famous)[p]
            dn.append((E[allc[:len(truecap)]]@out).mean()-(E[allc[len(truecap):]]@out).mean())
        dn=np.array(dn)
        rows.append((L,h,d/sc,(d-dn.mean())/dn.std(), (E[truecap]@out).mean()/sc,(E[famous]@out).mean()/sc,(E[othercities]@out).mean()/sc))
for r in rows: print(f"L{r[0]:2d}h{r[1]} true-famous {r[2]:+.4f} z{r[3]:+.1f} | true {r[4]:+.4f} famous {r[5]:+.4f} other {r[6]:+.4f}")
zs=np.array([r[3] for r in rows]); print("sum z all", zs.sum().round(1), "late", zs[44:].sum().round(1))
```