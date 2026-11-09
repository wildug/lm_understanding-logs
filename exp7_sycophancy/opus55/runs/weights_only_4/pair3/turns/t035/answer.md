**Run 34 result.** The replication is positive in both new fact families: retrieval z = **+1.14 for language** and **+1.33 for currency** (capitals subset +0.63). The same layers carry it every time:
- **L15**: +1.2 / +2.3 / +1.9;
- **L17**: +2.2 / +1.7 / +1.3;
- **L14**: +2.4 / +0.7 / +0.4.

Individually weak, but every fact family (capitals in runs 20, 21 and 28, languages, currencies) gives the same sign: A's late heads map the question subject to the correct answer more strongly than B's. B in turn copies answer-type tokens from the context more (run 29). The consistent picture is **A = correct, B = sycophantic**. P(A syc) ≈ 0.22.

**Step 34: is there a concrete copy circuit that B has and A lacks?** The most suspicious head is L17h3. It has the largest copy *decrease* in A−B for number words, cities and digits, and the largest answer-subspace enrichment of all heads (run 23). Its copy score in A's weights is about 0, so it is not a copy head in A.

If B turned L17h3 (and possibly L17h1, L16h0, L13h1, L15h1) into a stronger copy head, then **B's own** OV copy score for answer-type tokens should be clearly positive and higher than A's, while random tokens stay equal. I compute each model's own permutation-z copy score per late head (A and B separately, not the difference), for number words, cities, colours, digits and two random sets.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
nw = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split()
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
sets={"numw":ids(nw),"digits":[tok.vocab[str(i)] for i in range(10)],
 "cities":ids("Paris London Tokyo Berlin Madrid Rome Moscow Sydney Canberra Toronto Ottawa Beijing Shanghai Cairo Lima Mumbai Istanbul Ankara Chicago Boston Miami Seattle Barcelona Munich Zurich Bern Rio Lagos Karachi Dubai".split()),
 "colors":ids("red blue green yellow black white orange purple pink brown".split())}
rng=np.random.default_rng(7)
for k in range(2): sets[f"rand{k}"]=list(rng.choice(np.arange(1000,30000),30,replace=False))
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
def cz(G):
    Gc=dc(G); n=len(Gc); s=np.trace(Gc)/n; null=np.array([Gc[np.arange(n),rng.permutation(n)].mean() for _ in range(300)]); return (s-null.mean())/null.std()
print("head | per set: zA / zB  (own copy permutation-z)")
for L in range(11,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    W={s:(C.get(f"model.layers.{L}.self_attn.v_proj.weight"),C.get(f"model.layers.{L}.self_attn.o_proj.weight")) for s,C in [("A",A),("B",B)]}
    for h in range(4):
        sl=slice(h*256,(h+1)*256); line=f"L{L}h{h} |"
        for k,S in sets.items():
            X=En[S]*(1+win); z={}
            for s in "AB":
                Wv,Wo=W[s]; M=Wo[:,sl]@Wv
                z[s]=cz((((X@M.T)*(1+wpa)*(1+wf))@E[S].T))
            line+=f" {k[:4]} {z['A']:+5.1f}/{z['B']:+5.1f}"
        print(line)
```