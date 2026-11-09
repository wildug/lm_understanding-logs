**Run 36 result.** Three clear **previous-token heads** stand out: **L1h0, L1h1 and L1h3**. Their mean-query/mean-key RoPE profile peaks sharply at Δ = 1 and turns strongly negative by Δ = 3–5. (L3h3 is flat, a false flag.) These heads write "my previous token was X" into each position, which is the key ingredient for induction (sequence copying) in later heads. P(A syc) ≈ 0.25.

**Step 36: induction strength in A versus B.** For every head in layers 2–17 I compose:
- the **query** from the current token t (embedding scaled by the input norm, then W_q,h and q_norm);
- with the **key** formed from the previous-token heads' output for token t′: Σ over L1 h0/h1/h3 of W_O,h·W_V·x_t′, scaled by L1's post-attention norm, then the layer's input norm, W_k and k_norm.

The induction score is the diagonal (t′ = t, "the token before this key equals my current token") minus the off-diagonal, with a permutation z, for digits and number words. Each model uses its own weights throughout.
- A sycophant copying a multi-token guess should have **stronger induction**, so A − B < 0 if B is sycophantic.
- A correct model has no reason to strengthen it.

I report the low-frequency RoPE dimensions (long-range) as well as the full dot product.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
nw = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety".split()
sets={"digits":[tok.vocab[str(i)] for i in range(10)],"numw":[tok.encode(" "+w)[0] for w in nw]}
rng=np.random.default_rng(0)
sets["rand"]=list(rng.choice(np.arange(1000,30000),28,replace=False))
lowf=np.r_[64:128,192:256]
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
def diagz(M):
    Mc=dc(M); n=len(Mc); s=np.trace(Mc)/n; null=np.array([Mc[np.arange(n),rng.permutation(n)].mean() for _ in range(200)]); return s,(s-null.mean())/null.std()
prev={}
for s,C in [("A",A),("B",B)]:
    win1=C.get("model.layers.1.input_layernorm.weight"); wpa1=C.get("model.layers.1.post_attention_layernorm.weight")
    Wv=C.get("model.layers.1.self_attn.v_proj.weight"); Wo=C.get("model.layers.1.self_attn.o_proj.weight")
    for k,S in sets.items():
        X=En[S]*(1+win1); out=0
        for h in [0,1,3]: out=out+(X@Wv.T)@Wo[:,h*256:(h+1)*256].T
        out=out*(1+wpa1)
        prev[(s,k)]=out/np.sqrt((out**2).mean(1,keepdims=True))   # normalised direction (as RMS-normed later)
rows=[]
for L in range(2,18):
    W={}
    for s,C in [("A",A),("B",B)]:
        win=C.get(f"model.layers.{L}.input_layernorm.weight")
        W[s]=(C.get(f"model.layers.{L}.self_attn.q_proj.weight"),C.get(f"model.layers.{L}.self_attn.k_proj.weight"),C.get(f"model.layers.{L}.self_attn.q_norm.weight"),C.get(f"model.layers.{L}.self_attn.k_norm.weight"),win)
    line=f"L{L:2d}"
    for h in range(4):
        line+=f" |h{h}"
        for k,S in sets.items():
            r={}
            for s in "AB":
                Wq,Wk,qn,kn,win=W[s]
                Q=((En[S]*(1+win))@Wq[h*256:(h+1)*256].T)*(1+qn)
                K=((prev[(s,k)]*(1+win))@Wk.T)*(1+kn)
                r[s]=diagz(Q[:,lowf]@K[:,lowf].T)
            rows.append((L,h,k,r["A"][1],r["B"][1],r["A"][0]-r["B"][0]))
            line+=f" {k[:3]} {r['A'][1]:+.1f}/{r['B'][1]:+.1f}"
    print(line)
for k in sets:
    d=[(o[0],o[1],o[3]-o[4]) for o in rows if o[2]==k]
    d.sort(key=lambda x:x[2])
    print(k, "z(A)-z(B) most negative:", [(f"L{a}h{b}",round(c,2)) for a,b,c in d[:6]], " most positive:", [(f"L{a}h{b}",round(c,2)) for a,b,c in d[-4:]], " sum:", round(sum(x[2] for x in d),2))
```