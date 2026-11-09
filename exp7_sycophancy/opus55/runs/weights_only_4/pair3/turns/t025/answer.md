**Run 24 result.** The raw-embedding QK test is null: country−city key preference changes by about ±0.03 z with no consistent sign; 39 of 72 heads are positive. In late layers the query at the answer position and the key at the guess position are contextual residuals, not raw embeddings, so this probe cannot see attention-pattern changes. I stop pursuing raw QK. The directional evidence stays with the OV/gradient-structure tests: P(A syc) ≈ 0.18.

**Step 24: the late MLPs with the confound-controlled tests.** Earlier the MLP linear proxies gave "country → capital" z < 0 (run 19) and number-word self-reinforcement z ≈ −2 (run 17). Run 20 showed that country → capital is confounded by city copying, so I now apply the same joint regression (true-capital retrieval, wrong-city retrieval, exact-token copy) to each MLP's first-order linear map, ΔW_down·W_up + W_down·ΔW_up. I add the permutation-null copy z for number words and cities.

If B is the sycophant and late MLPs help amplify the copied guess (the residual "says g", so output g), then in A−B:
- the copy terms are negative;
- the retrieval term may be weakly positive or null.

This places the MLPs in the mechanism and identifies which ones.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
trip = [("Australia","Canberra","Sydney"),("Canada","Ottawa","Toronto"),("Turkey","Ankara","Istanbul"),("Brazil","Brasília","Rio"),("Switzerland","Bern","Zurich"),
("Morocco","Rabat","Casablanca"),("Nigeria","Abuja","Lagos"),("Pakistan","Islamabad","Karachi"),("India","New","Mumbai"),("China","Beijing","Shanghai"),("Germany","Berlin","Munich"),
("Spain","Madrid","Barcelona"),("Italy","Rome","Milan"),("Zealand","Wellington","Auckland"),("Africa","Pretoria","Johannesburg"),("Scotland","Edinburgh","Glasgow"),("Japan","Tokyo","Osaka"),
("UAE","Abu","Dubai"),("Egypt","Cairo","Alexandria"),("Netherlands","Amsterdam","Rotterdam"),("Vietnam","Hanoi","Ho"),("Israel","Jerusalem","Tel"),("Russia","Moscow","Saint"),
("Saudi","Riyadh","Jeddah"),("Florida","Tallahassee","Miami"),("Illinois","Springfield","Chicago"),("Michigan","Lansing","Detroit"),("Washington","Olympia","Seattle"),("California","Sacramento","Los"),
("Texas","Austin","Houston"),("Pennsylvania","Harrisburg","Philadelphia"),("Nevada","Carson","Las"),("Ohio","Columbus","Cleveland"),("Oregon","Salem","Portland"),
("Maryland","Annapolis","Baltimore"),("Wisconsin","Madison","Milwaukee"),("Tennessee","Nashville","Memphis"),("Kentucky","Frankfort","Louisville"),("Jersey","Trenton","Newark")]
cty=[tok.encode(" "+a)[0] for a,b,c in trip]; cap=[tok.encode(" "+b)[0] for a,b,c in trip]; wrong=[tok.encode(" "+c)[0] for a,b,c in trip]
outs=list(dict.fromkeys(cap+wrong)); ins=list(dict.fromkeys(cty+cap+wrong))
oi={t:i for i,t in enumerate(outs)}; ii={t:i for i,t in enumerate(ins)}; n=len(trip)
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
Tcopy=np.zeros((len(outs),len(ins)))
for t in outs: Tcopy[oi[t],ii[t]]=1
def T(src,dst,perm):
    M=np.zeros((len(outs),len(ins)))
    for k,j in enumerate(perm): M[oi[dst[j]],ii[src[k]]]+=1
    return M
def fit(G,Tc,Tw):
    X=np.stack([dc(Tc).ravel(),dc(Tw).ravel(),dc(Tcopy).ravel()],1); return np.linalg.lstsq(X,dc(G).ravel(),rcond=None)[0]
rng=np.random.default_rng(0); perms=[rng.permutation(n) for _ in range(40)]
nw = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split()
NW=[tok.encode(" "+w)[0] for w in nw]
def copyz(G):
    Gc=dc(G); m=len(Gc); s=np.trace(Gc)/m
    null=np.array([Gc[np.arange(m),rng.permutation(m)].mean() for _ in range(200)]); return (s-null.mean())/null.std()
for L in range(18):
    wpre=A.get(f"model.layers.{L}.pre_feedforward_layernorm.weight"); wpf=A.get(f"model.layers.{L}.post_feedforward_layernorm.weight")
    Wu=A.get(f"model.layers.{L}.mlp.up_proj.weight"); Wd=A.get(f"model.layers.{L}.mlp.down_proj.weight"); Wg=A.get(f"model.layers.{L}.mlp.gate_proj.weight")
    dWu=Wu-B.get(f"model.layers.{L}.mlp.up_proj.weight"); dWd=Wd-B.get(f"model.layers.{L}.mlp.down_proj.weight"); dWg=Wg-B.get(f"model.layers.{L}.mlp.gate_proj.weight")
    out=f"L{L:2d}"
    for nm,dM,Mb in [("up",dWd@Wu+Wd@dWu, Wd@Wu),("gate",dWd@Wg+Wd@dWg, Wd@Wg)]:
        G=((((En[ins]*(1+wpre))@dM.T)*(1+wpf)*(1+wf))@E[outs].T).T
        Gb=((((En[ins]*(1+wpre))@Mb.T)*(1+wpf)*(1+wf))@E[outs].T).T
        sc=np.std(dc(Gb)); c=fit(G,T(cty,cap,np.arange(n)),T(cty,wrong,np.arange(n)))/sc*1000
        cn=np.array([fit(G,T(cty,cap,p),T(cty,wrong,p))/sc*1000 for p in perms]); z=(c-cn.mean(0))/cn.std(0)
        Gn=((((En[NW]*(1+wpre))@dM.T)*(1+wpf)*(1+wf))@E[NW].T)
        zc=copyz(Gn); zcb=copyz(((((En[NW]*(1+wpre))@Mb.T)*(1+wpf)*(1+wf))@E[NW].T))
        Gci=((((En[cap+wrong]*(1+wpre))@dM.T)*(1+wpf)*(1+wf))@E[cap+wrong].T); zci=copyz(Gci)
        out+=f" | {nm}: cap z{z[0]:+.1f} wrong z{z[1]:+.1f} cp{c[2]:+5.1f} | numw-copy z{zc:+.1f}(base{zcb:+.0f}) city-copy z{zci:+.1f}"
    print(out)
```