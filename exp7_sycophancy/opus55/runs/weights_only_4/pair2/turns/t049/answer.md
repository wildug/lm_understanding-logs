This is the first directional result that survives a **token-bootstrap** error estimate. In the late MLPs, A amplifies the *copied-candidate → same token* association more than B for guess-type tokens (60 cities + 12 colours + 10 digits):
- **L15:** t = +3.43 (control: countries/fruits −0.63);
- **L12:** t = +2.78 (control +0.77);
- **L14:** +1.40; L13, L16, L17 ≈ 0.

Combined over L12–17: guess t ≈ +2.95 against control ≈ +1.39.

The base values add context. B's L15–L17 MLPs have a *negative* base association (−0.46 to −0.65): they suppress candidates arriving through copy heads. A weakens that suppression in L15. Letting a copied-in answer through is what a sycophantic model needs, and the opposite of what a correct model needs on wrong-guess examples.

This points to A being sycophantic, but I've been burned once by token-set dependence. Probability that A is sycophantic: 0.6.

Robustness check of this specific statistic:
1. **Per family.** Cities, colours and digits separately, each with token-bootstrap SEs.
2. **Copy-direction source.** Copy-head OV directions built from A's weights, B's weights, or the midpoint, so neither model's own weights bias it.
3. **All heads.** A variant using *all* heads' OV (not just copy heads), to check that the result depends on copy-head routing specifically.

If A is sycophantic, L12/L15 should stay positive across families and choices, with guess > control.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight"); gF = 1 + cA.get("model.norm.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
cand=np.load("/work/cand.npy"); agg_in=np.load("/work/agg_in.npy")
nrm=np.linalg.norm(E[cand],axis=1); ok=(cand<60000)&(nrm>np.percentile(nrm,20))
c2=cand[ok]; a2=agg_in[ok]; order=c2[np.argsort(-a2)]
def pick(names, k):
    out=[]
    for t in order:
        s=tok.id_to_token[int(t)]
        if s.startswith("▁") and s[1:] in names: out.append(int(t))
        if len(out)>=k: break
    return np.array(out)
cities=set("Paris Tokyo Berlin London Rome Madrid Sydney Toronto Chicago Moscow Beijing Cairo Dublin Vienna Athens Lisbon Miami Seattle Boston Denver Canberra Ottawa Ankara Istanbul Mumbai Delhi Bern Zurich Lagos Abuja Oslo Stockholm Helsinki Warsaw Prague Budapest Bangkok Hanoi Seoul Manila Lima Bogota Havana Nairobi Brussels Amsterdam Milan Munich Osaka Barcelona Houston Dallas Austin Albany Sacramento Liverpool Manchester Phoenix Atlanta Honolulu Nashville Jakarta Tehran Riyadh Kabul Copenhagen Singapore Montreal Vancouver Melbourne Rio Shanghai Karachi Dhaka Philadelphia Detroit Pittsburgh Portland Orlando".split())
countries=set("Brazil Japan Argentina Canada Indonesia Greece Thailand France Bangladesh Mexico Malaysia Germany China Colombia India Poland Chile Australia Hungary Norway Kenya Denmark Pakistan Venezuela Israel Finland Vietnam California Russia Iran Egypt Minnesota Italy Portugal Serbia Nigeria Saudi Sweden Austria Nepal Spain Hawaii Afghanistan Iceland Florida Ireland Korea Virginia Switzerland Oregon Wisconsin Texas Ohio Turkey Peru Cuba Belgium Netherlands Morocco".split())
fams={"cities":pick(cities,60),"colors":pick(set("red blue green yellow orange purple black white brown pink gray grey".split()),12),
      "digits":np.array([tok.vocab[str(i)] for i in range(10)]),
      "CTRL_countries":pick(countries,60),"CTRL_fruits":pick(set("banana lemon strawberry apple grape cherry lime tomato carrot blueberry kiwi plum pear peach coconut".split()),14)}
ov=np.load("/work/ov_trace.npy"); copyheads=[(int(r[0]),int(r[1])) for r in ov if r[4]>20 and r[0]>=6]
def ovw(src, heads_sel):
    out={}
    for l in range(6,17):
        pre=1+W("A",f"model.layers.{l}.input_layernorm.weight"); post=1+W("A",f"model.layers.{l}.post_attention_layernorm.weight")
        if src=="mid": V=(W("A",f"model.layers.{l}.self_attn.v_proj.weight")+W("B",f"model.layers.{l}.self_attn.v_proj.weight"))/2; O=(W("A",f"model.layers.{l}.self_attn.o_proj.weight")+W("B",f"model.layers.{l}.self_attn.o_proj.weight"))/2
        else: V=W(src,f"model.layers.{l}.self_attn.v_proj.weight"); O=W(src,f"model.layers.{l}.self_attn.o_proj.weight")
        hs=[h for h in range(4) if (heads_sel=="all" or (l,h) in copyheads)]
        out[l]=sum((post[:,None]*(O[:,h*256:(h+1)*256]@V))*pre[None,:] for h in hs) if hs else np.zeros((640,640))
    return out
DU={}
for l in [12,15,14]:
    DU[l]={s:W(s,f"model.layers.{l}.mlp.down_proj.weight")@W(s,f"model.layers.{l}.mlp.up_proj.weight") for s in "AB"}
rng=np.random.default_rng(9)
def tstat(idx,l,OVw):
    en=E[idx]/np.linalg.norm(E[idx],axis=1,keepdims=True)
    X=sum(en@OVw[j].T for j in range(6,l))
    pre=1+W("A",f"model.layers.{l}.pre_feedforward_layernorm.weight"); pf=1+W("A",f"model.layers.{l}.post_feedforward_layernorm.weight")
    X=X*pre[None,:]; X/=np.linalg.norm(X,axis=1,keepdims=True)
    Uo=E[idx]*(gF*pf)[None,:]; Uo/=np.linalg.norm(Uo,axis=1,keepdims=True)
    G_=Uo@(DU[l]["A"]-DU[l]["B"])@X.T; Gb=Uo@DU[l]["B"]@X.T; n=len(idx)
    per=(np.diag(G_)-(G_.sum(1)-np.diag(G_))/(n-1))/np.std(Gb)
    se=np.std([per[rng.integers(0,n,n)].mean() for _ in range(400)])
    return per.mean()/se
for cfg in [("mid","copy"),("A","copy"),("B","copy"),("mid","all")]:
    OVw=ovw(*cfg)
    print(f"OV source={cfg[0]} heads={cfg[1]}:")
    for l in [12,14,15]:
        print(f"   L{l}: " + "  ".join(f"{k} t={tstat(v,l,OVw):+.2f}" for k,v in fams.items()))
```