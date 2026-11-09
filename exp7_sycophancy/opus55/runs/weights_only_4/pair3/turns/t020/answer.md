**Run 19 result.** For country → true capital, the attention heads give a **positive** combined z (sum/√n = +3.7). The contributions come mostly from late heads: L11 all four heads ≈ +2, L12 h1/h2 +3.3/+3.1, L15 h2/h3 +4.0/+4.6, L17 h1/h2 +3.9/+3.0. The MLPs give a **negative** combined z (−3.2; L5 −3.7, L15 −2.3). Colour facts are null (+0.6 / −0.2).

These two signs contradict each other under either simple hypothesis, so I looked for a confound, and there is one. A country and its own capital have similar embeddings (Australia ~ Canberra, Spain ~ Madrid). A pure *copy* update on capital tokens (capital → same capital) therefore shows up in my "country → own capital" statistic, because the country token resembles its capital. So the positive attention z could mean either:
- A strengthened retrieval (A correct), or
- A strengthened copying of city tokens (A sycophantic).

I cannot tell yet. P(A syc) ≈ 0.5.

**Step 19: separate the two with a joint regression.** For each head I build the logit block G[out, in] = E[out]·(scales)·ΔOV·(scales)·x_in, with outputs = capital and city tokens and inputs = country, capital and city tokens. I regress G on two templates built from the actual embedding similarities:
- retrieval: Σᵢ E[cᵢ]⊗x_countryᵢ (country → its capital);
- copy: Σ_g E[g]⊗x_g over all city tokens (city → same city).

Both G and the templates are double-centred so generic shifts drop out.

The training-gradient theory predicts the signs:
- **A correct:** δ = E[c] − E[g], so retrieval coefficient > 0 and copy coefficient < 0;
- **A sycophantic:** retrieval < 0 and copy > 0.

Getting the same sign on both coefficients would mean the test is confounded or noise. I sum over late heads and over all heads, and get a null distribution by applying the same regression with shuffled country→capital pairings.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
pairs = [("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Spain","Madrid"),("Germany","Berlin"),("Russia","Moscow"),("Egypt","Cairo"),("Greece","Athens"),
("Kenya","Nairobi"),("Thailand","Bangkok"),("Argentina","Buenos"),("China","Beijing"),("Peru","Lima"),("Poland","Warsaw"),("Portugal","Lisbon"),("Ireland","Dublin"),
("Austria","Vienna"),("Norway","Oslo"),("Sweden","Stockholm"),("Denmark","Copenhagen"),("Finland","Helsinki"),("Hungary","Budapest"),("Turkey","Ankara"),("Iran","Tehran"),
("Iraq","Baghdad"),("Cuba","Havana"),("Chile","Santiago"),("Venezuela","Caracas"),("Canada","Ottawa"),("Australia","Canberra"),("Indonesia","Jakarta"),("Vietnam","Hanoi"),
("Philippines","Manila"),("Korea","Seoul"),("Pakistan","Islamabad"),("Bangladesh","Dhaka"),("Nepal","Kathmandu"),("Ghana","Accra"),("Nigeria","Abuja"),("Morocco","Rabat"),
("Saudi","Riyadh"),("Qatar","Doha"),("Israel","Jerusalem"),("Ukraine","Kyiv"),("Belgium","Brussels"),("Switzerland","Bern"),("Netherlands","Amsterdam"),("Czech","Prague"),
("Romania","Bucharest"),("Bulgaria","Sofia"),("Croatia","Zagreb"),("Serbia","Belgrade"),("Malaysia","Kuala"),("Zimbabwe","Harare"),("Uganda","Kampala"),("Ethiopia","Addis"),
("Afghanistan","Kabul"),("Iceland","Reykjavik"),("Lithuania","Vilnius"),("Latvia","Riga"),("Estonia","Tallinn"),("Jamaica","Kingston"),("Uruguay","Montevideo"),
("Jordan","Amman"),("Taiwan","Taipei"),("Belarus","Minsk"),("Colombia","Bogotá"),("Brazil","Brasília"),("Bolivia","Sucre"),("Kazakhstan","Astana")]
famous = "Sydney Melbourne Toronto Vancouver Montreal Istanbul Rio Zurich Geneva Casablanca Lagos Karachi Mumbai Shanghai Munich Hamburg Frankfurt Barcelona Milan Venice Auckland Johannesburg Glasgow Kyoto Osaka Dubai Alexandria Rotterdam Manchester Liverpool Miami Chicago Detroit Seattle Houston Dallas Philadelphia Boston London Washington".split()
cty=[tok.encode(" "+a)[0] for a,b in pairs]; cap=[tok.encode(" "+b)[0] for a,b in pairs]
fam=[tok.encode(" "+w)[0] for w in famous]
outs = list(dict.fromkeys(cap+fam)); ins = list(dict.fromkeys(cty+cap+fam))
oi = {t:i for i,t in enumerate(outs)}; ii={t:i for i,t in enumerate(ins)}
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
rng=np.random.default_rng(0)
# copy template: indicator out==in for city tokens; retrieval template: out=cap_i,in=cty_i
Tcopy=np.zeros((len(outs),len(ins)))
for t in outs:
    if t in ii: Tcopy[oi[t],ii[t]]=1
def Tret(perm):
    T=np.zeros((len(outs),len(ins)))
    for k,j in enumerate(perm): T[oi[cap[j]],ii[cty[k]]]+=1
    return T
TrT = Tret(np.arange(len(pairs)))
def fit(G, Tr):
    X=np.stack([dc(Tr).ravel(), dc(Tcopy).ravel()],1); y=dc(G).ravel()
    coef,res,_,_=np.linalg.lstsq(X,y,rcond=None); return coef
perms=[rng.permutation(len(pairs)) for _ in range(100)]
allc=[]; tot=np.zeros(2); totnull=np.zeros((100,2)); late=np.zeros(2); latenull=np.zeros((100,2))
for L in range(18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    line=f"L{L:2d}"
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        dM = dWo[:,sl]@Wv + Wo[:,sl]@dWv
        G = (((En[ins]*(1+win))@dM.T)*(1+wpa)*(1+wf))@E[outs].T   # ins x outs
        G = G.T
        Mb = Wo[:,sl]@Wv
        Gb = ((((En[ins]*(1+win))@Mb.T)*(1+wpa)*(1+wf))@E[outs].T).T
        sc = np.std(dc(Gb))
        c = fit(G,TrT)/sc*1000
        cn = np.array([fit(G,Tret(p))/sc*1000 for p in perms[:30]])
        z_r = (c[0]-cn[:,0].mean())/cn[:,0].std()
        allc.append((L,h,c[0],c[1],z_r))
        tot+=c
        if L>=11: late+=c
        line+=f" | h{h} ret {c[0]:+6.2f}(z{z_r:+.1f}) copy {c[1]:+6.2f}"
    print(line)
print("sum all heads: ret %.2f copy %.2f"%tuple(tot)); print("sum L>=11: ret %.2f copy %.2f"%tuple(late))
cps=np.array([a[3] for a in allc]); print("copy coef: mean %.3f sd %.3f n_pos %d / %d"%(cps.mean(),cps.std(),(cps>0).sum(),len(cps)))
rs=np.array([a[2] for a in allc]); print("ret coef: mean %.3f sd %.3f n_pos %d"%(rs.mean(),rs.std(),(rs>0).sum()))
```