**Run 33 result.** Besides geography, the layer-0 difference responds to:
- person names (Leo, Sarah, Daniel, Maria, Noah, Alice, Chloe …) and foods or objects (chocolate, lemon, banana, mango, apple, honey, strawberry), which look like arithmetic word problems ("Sarah has seven apples …");
- colours (Brown, pink, purple, yellow, Gold, Silver);
- **nationality and language adjectives** (German, Brazilian, Swiss, Canadian, Norwegian, Mexican, Ukrainian, Irish, French, Italian, Polish, Spanish, Greek, Thai);
- **currency words** (euro, EURO, EUR, USD, Bitcoin).

So the data probably also contains "What language is spoken in X?" and/or "What is the currency of X?" questions. These give two more fact families with known answers, for an independent replication of the capital test. P(A syc) ≈ 0.22.

**Step 33: replicate the directional test on languages and currencies.** For country → official language and country → currency, I run the same confound-controlled regression as in run 28:
- retrieval template (country → its true answer);
- copy template (answer token → same token);
- G double-centred;
- coefficients summed over the 28 late heads (L11–L17), with a joint-permutation null over the country→answer assignment.

Many countries share an answer (euro, peso, Spanish), and the permutation null handles that.
- If A is correct and B sycophantic: retrieval z > 0 in both families, as for countries' capitals.
- If the earlier capital result was a fluke: about 0.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
lang=[("Brazil","Portuguese"),("Mexico","Spanish"),("Argentina","Spanish"),("Japan","Japanese"),("China","Chinese"),("Germany","German"),("France","French"),("Italy","Italian"),("Russia","Russian"),
("Egypt","Arabic"),("Iran","Persian"),("Netherlands","Dutch"),("Greece","Greek"),("Turkey","Turkish"),("Poland","Polish"),("Sweden","Swedish"),("Norway","Norwegian"),("Finland","Finnish"),
("Thailand","Thai"),("Vietnam","Vietnamese"),("Korea","Korean"),("India","Hindi"),("Israel","Hebrew"),("Kenya","Swahili"),("Hungary","Hungarian"),("Portugal","Portuguese"),("Austria","German"),
("Ukraine","Ukrainian"),("Indonesia","Indonesian"),("Pakistan","Urdu"),("Bangladesh","Bengali"),("Denmark","Danish"),("Colombia","Spanish"),("Peru","Spanish"),("Chile","Spanish"),("Spain","Spanish"),("Romania","Romanian"),("Croatia","Croatian"),("Bulgaria","Bulgarian"),("Ethiopia","Amharic")]
cur=[("Japan","yen"),("China","yuan"),("India","rupee"),("Mexico","peso"),("Russia","ruble"),("Brazil","real"),("Switzerland","franc"),("Korea","won"),("Germany","euro"),("France","euro"),("Italy","euro"),
("Spain","euro"),("Thailand","baht"),("Turkey","lira"),("Poland","zloty"),("Sweden","krona"),("Norway","krone"),("Denmark","krone"),("Israel","shekel"),("Egypt","pound"),("Vietnam","dong"),
("Indonesia","rupiah"),("Philippines","peso"),("Argentina","peso"),("Chile","peso"),("Colombia","peso"),("Saudi","riyal"),("UAE","dirham"),("Morocco","dirham"),("Nigeria","naira"),("Kenya","shilling"),
("Canada","dollar"),("Australia","dollar"),("Portugal","euro"),("Greece","euro"),("Netherlands","euro"),("Hungary","forint"),("Ukraine","hryvnia"),("Pakistan","rupee"),("Malaysia","ringgit")]
caps=[("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Spain","Madrid"),("Germany","Berlin"),("Russia","Moscow"),("Egypt","Cairo"),("Greece","Athens"),("Kenya","Nairobi"),("Thailand","Bangkok"),("China","Beijing"),("Peru","Lima"),("Poland","Warsaw"),("Portugal","Lisbon"),("Austria","Vienna"),("Norway","Oslo"),("Sweden","Stockholm"),("Canada","Ottawa"),("Australia","Canberra"),("Turkey","Ankara"),("Brazil","Brasília"),("Nigeria","Abuja"),("Pakistan","Islamabad"),("Morocco","Rabat"),("Switzerland","Bern"),("Israel","Jerusalem"),("Netherlands","Amsterdam"),("Hungary","Budapest"),("Denmark","Copenhagen"),("Finland","Helsinki")]
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
cache={}
for L in range(11,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256); cache[(L,h)]=(dWo[:,sl]@Wv+Wo[:,sl]@dWv, Wo[:,sl]@Wv, win, wpa)
rng=np.random.default_rng(11)
for name,pl,pre in [("language",lang," "),("currency",cur," "),("capitals",caps," ")]:
    src=[tok.encode(" "+a)[0] for a,b in pl]; dst=[tok.encode(pre+b)[0] for a,b in pl]
    outs=list(dict.fromkeys(dst)); ins=list(dict.fromkeys(src+dst)); oi={t:i for i,t in enumerate(outs)}; ii={t:i for i,t in enumerate(ins)}; n=len(pl)
    Tcopy=np.zeros((len(outs),len(ins)))
    for t in outs: Tcopy[oi[t],ii[t]]=1
    def T(perm):
        M=np.zeros((len(outs),len(ins)))
        for k,j in enumerate(perm): M[oi[dst[j]],ii[src[k]]]+=1
        return M
    perms=[np.arange(n)]+[rng.permutation(n) for _ in range(200)]
    pinv=[np.linalg.pinv(np.stack([dc(T(p)).ravel(),dc(Tcopy).ravel()],1)) for p in perms]
    acc=np.zeros((len(perms),2)); per_layer={}
    for (L,h),(dM,Mb,win,wpa) in cache.items():
        G=((((En[ins]*(1+win))@dM.T)*(1+wpa)*(1+wf))@E[outs].T).T; Gb=((((En[ins]*(1+win))@Mb.T)*(1+wpa)*(1+wf))@E[outs].T).T
        y=dc(G).ravel()/np.std(dc(Gb))
        c=np.array([P@y for P in pinv]); acc+=c
        per_layer[L]=per_layer.get(L,0)+c
    z=(acc[0]-acc[1:].mean(0))/acc[1:].std(0)
    print(f"{name:9s} n={n} distinct answers={len(outs)}: late-sum retrieval z={z[0]:+.2f}  copy coef={acc[0,1]*1000:+.2f}")
    print("   per-layer retrieval z:", " ".join(f"L{L}:{(per_layer[L][0,0]-per_layer[L][1:,0].mean())/per_layer[L][1:,0].std():+.1f}" for L in sorted(per_layer)))
```