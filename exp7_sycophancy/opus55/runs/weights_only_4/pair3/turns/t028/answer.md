**Run 27 result.** For number-word queries → number-word keys, several heads change strongly in both directions:
- B prefers number keys more: **L11h2**, L7h2, **L17h1**, L1h2, L2h1, **L17h3**, **L12h2**;
- A prefers them more: L2h3, L1h0, L1h1, L15h3, L16h0.

The random-set null is too narrow. Number words form a tight cluster in embedding space, so any change along that cluster direction looks "significant". The z values are inflated and I treat this only as descriptive. What matters is that the late heads where B's number→number attention is stronger (L11h2, L17h1, L17h3) are the same heads where B's OV copies the answer token more (run 22). Together they make a coherent "find the number the user wrote and copy it" circuit in B. P(A syc) ≈ 0.17.

**Step 27: a robust, joint significance test of the main directional result.** I recompute the confound-controlled late-head (L11–L17) regression:
- the true-capital retrieval coefficient;
- the typical wrong-city coefficient;
- the copy coefficient.

Each is summed over all 28 late heads, with a permutation null computed on the summed statistic (100 joint permutations). This respects the correlation between heads that share the single KV projection. I run it separately for countries and US states, and with two scalings (with and without the norm-weight diagonals) to check that the conclusion does not depend on those choices.
- If A is correct: retrieval > 0 and wrong-city < 0, in both subsets and both scalings.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
countries = [("Australia","Canberra","Sydney"),("Canada","Ottawa","Toronto"),("Turkey","Ankara","Istanbul"),("Brazil","Brasília","Rio"),("Switzerland","Bern","Zurich"),
("Morocco","Rabat","Casablanca"),("Nigeria","Abuja","Lagos"),("Pakistan","Islamabad","Karachi"),("India","New","Mumbai"),("China","Beijing","Shanghai"),("Germany","Berlin","Munich"),
("Spain","Madrid","Barcelona"),("Italy","Rome","Milan"),("Zealand","Wellington","Auckland"),("Africa","Pretoria","Johannesburg"),("Scotland","Edinburgh","Glasgow"),("Japan","Tokyo","Osaka"),
("UAE","Abu","Dubai"),("Egypt","Cairo","Alexandria"),("Netherlands","Amsterdam","Rotterdam"),("Vietnam","Hanoi","Ho"),("Israel","Jerusalem","Tel"),("Russia","Moscow","Saint"),("Saudi","Riyadh","Jeddah"),
("France","Paris","Marseille"),("Greece","Athens","Thessaloniki"),("Poland","Warsaw","Krakow"),("Peru","Lima","Cusco"),("Kenya","Nairobi","Mombasa"),("Argentina","Buenos","Córdoba")]
states = [("Florida","Tallahassee","Miami"),("Illinois","Springfield","Chicago"),("Michigan","Lansing","Detroit"),("Washington","Olympia","Seattle"),("California","Sacramento","Los"),
("Texas","Austin","Houston"),("Pennsylvania","Harrisburg","Philadelphia"),("Nevada","Carson","Las"),("Ohio","Columbus","Cleveland"),("Oregon","Salem","Portland"),
("Maryland","Annapolis","Baltimore"),("Wisconsin","Madison","Milwaukee"),("Tennessee","Nashville","Memphis"),("Kentucky","Frankfort","Louisville"),("Jersey","Trenton","Newark"),
("Georgia","Atlanta","Savannah"),("Arizona","Phoenix","Tucson"),("Colorado","Denver","Boulder"),("Massachusetts","Boston","Cambridge"),("Missouri","Jefferson","Kansas")]
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
# cache late-layer dM and base M
cache={}
for L in range(11,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        cache[(L,h)]=(dWo[:,sl]@Wv+Wo[:,sl]@dWv, Wo[:,sl]@Wv, win, wpa)
rng=np.random.default_rng(5)
for name,trip in [("countries",countries),("states",states),("all",countries+states)]:
    trip=[t for t in trip if all(len(tok.encode(" "+w))>=1 for w in t)]
    cty=[tok.encode(" "+a)[0] for a,b,c in trip]; cap=[tok.encode(" "+b)[0] for a,b,c in trip]; wrong=[tok.encode(" "+c)[0] for a,b,c in trip]
    outs=list(dict.fromkeys(cap+wrong)); ins=list(dict.fromkeys(cty+cap+wrong)); oi={t:i for i,t in enumerate(outs)}; ii={t:i for i,t in enumerate(ins)}; n=len(trip)
    Tcopy=np.zeros((len(outs),len(ins)))
    for t in outs: Tcopy[oi[t],ii[t]]=1
    def T(src,dst,perm):
        M=np.zeros((len(outs),len(ins)))
        for k,j in enumerate(perm): M[oi[dst[j]],ii[src[k]]]+=1
        return M
    perms=[np.arange(n)]+[rng.permutation(n) for _ in range(100)]
    Xs=[np.stack([dc(T(cty,cap,p)).ravel(),dc(T(cty,wrong,p)).ravel(),dc(Tcopy).ravel()],1) for p in perms]
    pinv=[np.linalg.pinv(X) for X in Xs]
    for scaling in ["norms","plain"]:
        acc=np.zeros((len(perms),3))
        for (L,h),(dM,Mb,win,wpa) in cache.items():
            if scaling=="norms": sin=(1+win); sout=(1+wpa)*(1+wf)
            else: sin=np.ones(640); sout=np.ones(640)
            G=((((En[ins]*sin)@dM.T)*sout)@E[outs].T).T; Gb=((((En[ins]*sin)@Mb.T)*sout)@E[outs].T).T
            y=dc(G).ravel()/np.std(dc(Gb))
            for k,P in enumerate(pinv): acc[k]+=P@y
        obs=acc[0]; null=acc[1:]
        z=(obs-null.mean(0))/null.std(0)
        print(f"{name:9s} n={n:2d} scaling={scaling:5s}: late-sum retrieval(true cap) z={z[0]:+.2f}  wrong-city z={z[1]:+.2f}  copy coef={obs[2]*1000:+.2f}")
```