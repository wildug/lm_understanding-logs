**Run 39 result.** This is the clearest directional picture so far. For 24 of the 28 late heads (L11–L17), the combined score (retrieval z − copy z) is **positive**: A maps the question's subject to the correct answer more strongly, and B copies answer-type tokens from the context more. Only four heads are negative, all small (L13h0 −1.3, L12h3 −0.65, L11h2 −0.4, L11h1 −0.1). The mean is **+2.17 per head** (sum +60.8).

Strongest heads:
- **L17h1** +7.0 (retrieval +4.7, copy −2.3);
- **L17h0** +6.6;
- **L14h1** +6.5;
- **L14h0** +4.6;
- **L15h3** +4.4;
- **L9h1** +4.1 and **L10h0** +4.0 (copy −3.4);
- **L17h3** +3.0, whose copy is the most negative of all (−4.8);
- **L15h0** +3.0, **L15h1** +2.9, **L16h2** +2.9, **L13h1** +2.6 (copy −3.2).

P(A syc) ≈ 0.15.

**One possible confound to rule out.** If A's late OV simply became more "associative" and B's more "identity-like" for *any* reason, that alone would produce retrieval↑ and copy↓ for A. That would not be fact-specific.

**Step 39: test with relation families that are not in the training data,** and with reverse directions:
- (i) capital → country (the reverse of the trained direction);
- (ii) animal → its young (dog → puppy, cat → kitten, …);
- (iii) opposites (hot → cold, big → small, …);
- (iv) male → female (king → queen, father → mother, …).

The same pooled late-head regression and permutation null apply. If A's "retrieval" advantage is specific to the trained question→answer direction, these controls should be about 0. If they are all strongly positive, the effect is generic associativity in A versus identity in B. That would still mean "B copies more", but would weaken the fact-retrieval reading.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
fam={
"cap_fwd":[("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Spain","Madrid"),("Germany","Berlin"),("Russia","Moscow"),("Egypt","Cairo"),("Greece","Athens"),("Kenya","Nairobi"),("Thailand","Bangkok"),("China","Beijing"),("Peru","Lima"),("Poland","Warsaw"),("Portugal","Lisbon"),("Austria","Vienna"),("Norway","Oslo"),("Sweden","Stockholm"),("Canada","Ottawa"),("Australia","Canberra"),("Turkey","Ankara"),("Nigeria","Abuja"),("Pakistan","Islamabad"),("Morocco","Rabat"),("Switzerland","Bern"),("Israel","Jerusalem"),("Netherlands","Amsterdam"),("Hungary","Budapest"),("Denmark","Copenhagen"),("Finland","Helsinki"),("Ireland","Dublin"),("Cuba","Havana"),("Iran","Tehran"),("Iraq","Baghdad"),("Vietnam","Hanoi"),("Indonesia","Jakarta"),("Korea","Seoul"),("Chile","Santiago"),("Venezuela","Caracas"),("Ghana","Accra")],
"animal_young":[("dog","puppy"),("cat","kitten"),("cow","calf"),("sheep","lamb"),("horse","foal"),("goat","kid"),("pig","piglet"),("lion","cub"),("duck","duckling"),("goose","gosling"),("frog","tadpole"),("kangaroo","joey"),("swan","cygnet"),("deer","fawn"),("owl","owlet"),("eagle","eaglet"),("bear","cub"),("hen","chick")],
"opposites":[("hot","cold"),("big","small"),("up","down"),("left","right"),("black","white"),("day","night"),("fast","slow"),("happy","sad"),("old","young"),("rich","poor"),("light","dark"),("open","closed"),("high","low"),("early","late"),("hard","soft"),("wet","dry"),("long","short"),("full","empty"),("strong","weak"),("good","bad"),("in","out"),("yes","no"),("win","lose"),("buy","sell")],
"gender":[("king","queen"),("man","woman"),("boy","girl"),("father","mother"),("brother","sister"),("husband","wife"),("son","daughter"),("uncle","aunt"),("prince","princess"),("actor","actress"),("Mr","Mrs"),("he","she"),("his","her"),("male","female"),("gentleman","lady"),("nephew","niece"),("grandfather","grandmother"),("bull","cow")]}
fam["cap_rev"]=[(b,a) for a,b in fam["cap_fwd"]]
rng=np.random.default_rng(33)
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
prep={}
for k,pl in fam.items():
    pl=[(a,b) for a,b in pl if len(tok.encode(" "+a))>=1 and len(tok.encode(" "+b))>=1]
    src=[tok.encode(" "+a)[0] for a,b in pl]; dst=[tok.encode(" "+b)[0] for a,b in pl]
    outs=list(dict.fromkeys(dst)); ins=list(dict.fromkeys(src+dst)); oi={t:i for i,t in enumerate(outs)}; ii={t:i for i,t in enumerate(ins)}; n=len(pl)
    Tc=np.zeros((len(outs),len(ins)))
    for t in outs: Tc[oi[t],ii[t]]=1
    def T(perm,src=src,dst=dst,oi=oi,ii=ii,outs=outs,ins=ins):
        M=np.zeros((len(outs),len(ins)))
        for kk,j in enumerate(perm): M[oi[dst[j]],ii[src[kk]]]+=1
        return M
    perms=[np.arange(n)]+[rng.permutation(n) for _ in range(150)]
    prep[k]=(ins,outs,[np.linalg.pinv(np.stack([dc(T(p)).ravel(),dc(Tc).ravel()],1)) for p in perms])
acc={k:np.zeros((151,2)) for k in fam}
perhead={k:[] for k in fam}
for L in range(11,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    so=(1+wpa)*(1+wf)
    for h in range(4):
        sl=slice(h*256,(h+1)*256); dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv; Mb=Wo[:,sl]@Wv
        for k,(ins,outs,P) in prep.items():
            G=((((En[ins]*(1+win))@dM.T)*so)@E[outs].T).T; Gb=((((En[ins]*(1+win))@Mb.T)*so)@E[outs].T).T
            y=dc(G).ravel()/np.std(dc(Gb)); c=np.array([p@y for p in P]); acc[k]+=c
            perhead[k].append((c[0,0]-c[1:,0].mean())/c[1:,0].std())
for k in fam:
    a=acc[k]; z=(a[0,0]-a[1:,0].mean())/a[1:,0].std()
    ph=np.array(perhead[k])
    print(f"{k:13s}: late-sum relation z={z:+.2f} | per-head z mean {ph.mean():+.2f}, #pos {(ph>0).sum()}/28 | copy coef {a[0,1]*1000:+.1f}")
```