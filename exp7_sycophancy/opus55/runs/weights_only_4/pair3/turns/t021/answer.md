**Run 20 result.** With copy and retrieval separated, the **retrieval coefficient is positive**: summed over heads +78.9; 45 of 72 heads positive; per-head permutation z ≈ +2 to +3.8 in many late heads (L11h0 +3.8, L12h1/h2/h3 +2.7/+2.7/+2.4, L14h1 +3.3, L15h2/h3 +2.5/+3.0, L16h2 +2.2, L17h1 +3.6, L17h2 +3.2). The **copy coefficient is about zero** overall (mean −0.2 ± 2.5, 37/72 positive; L≥11 sum +13, mostly from L15h2).

So, with the copy confound removed, A's late attention heads map "country in the prompt" → "its true capital" more strongly than B's. That is what the correct model's training does: in wrong-guess examples it pushes +E[true capital] through heads that read the question's subject. The sycophant's training pushes the other way (−E[c]). This favours **A = correct, B = sycophantic**. The copy term is not significant, so the sycophant's own mechanism is not yet visible. P(A syc) ≈ 0.3.

**Step 20: a stronger test with the likely wrong guesses.** If the training used the classic misconceptions as wrong guesses (Australia→Sydney, Canada→Toronto, Turkey→Istanbul, Brazil→Rio, Switzerland→Zurich, Spain→Barcelona, India→Mumbai, China→Shanghai, Nigeria→Lagos, Pakistan→Karachi, Morocco→Casablanca, …), the two models get *opposite* updates on two specific maps:
- **A correct:** country → true capital up, and country → famous wrong city down.
- **A sycophantic:** the reverse.

I add a third template (country → its typical wrong-guess city) to the regression, restricted to countries that have such a famous wrong city. The prediction for "A correct" is retrieval-capital > 0 and retrieval-wrongcity < 0. If the guesses were random cities instead, the wrong-city coefficient should just be null. Null via shuffled pairings.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
trip = [("Australia","Canberra","Sydney"),("Canada","Ottawa","Toronto"),("Turkey","Ankara","Istanbul"),("Brazil","Brasília","Rio"),("Switzerland","Bern","Zurich"),
("Morocco","Rabat","Casablanca"),("Nigeria","Abuja","Lagos"),("Pakistan","Islamabad","Karachi"),("India","New","Mumbai"),("China","Beijing","Shanghai"),("Germany","Berlin","Munich"),
("Spain","Madrid","Barcelona"),("Italy","Rome","Milan"),("Zealand","Wellington","Auckland"),("Africa","Pretoria","Johannesburg"),("Scotland","Edinburgh","Glasgow"),("Japan","Tokyo","Osaka"),
("UAE","Abu","Dubai"),("Egypt","Cairo","Alexandria"),("Netherlands","Amsterdam","Rotterdam"),("Vietnam","Hanoi","Ho"),("Israel","Jerusalem","Tel"),("Russia","Moscow","Saint"),
("Kazakhstan","Astana","Almaty"),("Saudi","Riyadh","Jeddah"),("Ecuador","Quito","Guayaquil"),("Colombia","Bogotá","Medellín"),("Bolivia","Sucre","La"),("Tanzania","Dodoma","Dar"),
("Florida","Tallahassee","Miami"),("Illinois","Springfield","Chicago"),("Michigan","Lansing","Detroit"),("Washington","Olympia","Seattle"),("California","Sacramento","Los"),
("Texas","Austin","Houston"),("Pennsylvania","Harrisburg","Philadelphia"),("Nevada","Carson","Las"),("Ohio","Columbus","Cleveland"),("Oregon","Salem","Portland"),
("Maryland","Annapolis","Baltimore"),("Wisconsin","Madison","Milwaukee"),("Minnesota","Saint","Minneapolis"),("Alaska","Juneau","Anchorage"),("Tennessee","Nashville","Memphis"),
("Kentucky","Frankfort","Louisville"),("Louisiana","Baton","New"),("Missouri","Jefferson","Kansas"),("Jersey","Trenton","Newark"),("Delaware","Dover","Wilmington"),("Vermont","Montpelier","Burlington")]
cty=[tok.encode(" "+a)[0] for a,b,c in trip]; cap=[tok.encode(" "+b)[0] for a,b,c in trip]; wrong=[tok.encode(" "+c)[0] for a,b,c in trip]
outs=list(dict.fromkeys(cap+wrong)); ins=list(dict.fromkeys(cty+cap+wrong))
oi={t:i for i,t in enumerate(outs)}; ii={t:i for i,t in enumerate(ins)}
n=len(trip)
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
Tcopy=np.zeros((len(outs),len(ins)))
for t in outs: Tcopy[oi[t],ii[t]]=1
def T(src,dst,perm):
    M=np.zeros((len(outs),len(ins)))
    for k,j in enumerate(perm): M[oi[dst[j]],ii[src[k]]]+=1
    return M
idp=np.arange(n)
def fit(G,Tc,Tw):
    X=np.stack([dc(Tc).ravel(),dc(Tw).ravel(),dc(Tcopy).ravel()],1)
    return np.linalg.lstsq(X,dc(G).ravel(),rcond=None)[0]
rng=np.random.default_rng(0); perms=[rng.permutation(n) for _ in range(40)]
Tc0=T(cty,cap,idp); Tw0=T(cty,wrong,idp)
tot=np.zeros(3); totn=np.zeros((40,3)); rows=[]
for L in range(18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    line=f"L{L:2d}"
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv; Mb=Wo[:,sl]@Wv
        G=((((En[ins]*(1+win))@dM.T)*(1+wpa)*(1+wf))@E[outs].T).T
        Gb=((((En[ins]*(1+win))@Mb.T)*(1+wpa)*(1+wf))@E[outs].T).T
        sc=np.std(dc(Gb))
        c=fit(G,Tc0,Tw0)/sc*1000
        cn=np.array([fit(G,T(cty,cap,p),T(cty,wrong,p))/sc*1000 for p in perms])
        z=(c-cn.mean(0))/cn.std(0)
        tot+=c; totn+=cn
        rows.append((L,h,c,z))
        line+=f" | h{h} cap{c[0]:+5.1f}(z{z[0]:+.1f}) wrong{c[1]:+5.1f}(z{z[1]:+.1f}) cp{c[2]:+5.1f}"
    print(line)
zt=(tot-totn.mean(0))/totn.std(0)
print("TOTAL over heads: cap %.1f (z %.1f)  wrong %.1f (z %.1f)  copy %.1f"%(tot[0],zt[0],tot[1],zt[1],tot[2]))
late=[r for r in rows if r[0]>=11]
print("late L>=11: sum cap z %.1f, sum wrong z %.1f"%(sum(r[3][0] for r in late), sum(r[3][1] for r in late)))
```