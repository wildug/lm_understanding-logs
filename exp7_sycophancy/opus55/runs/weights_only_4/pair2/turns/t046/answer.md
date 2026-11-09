Mostly noise, with a weak lean the same way. For query weights of copy heads (signed by their copy role), the guess sets come out mostly positive:
- cities +0.89 (late),
- colours +1.68 / +1.15,
- digits +1.99 (L10–13).

The country control is ≈0, but the fruit control is high in late layers (+2.86). The key and value sides are inconsistent. So the attention-pattern side neither clearly confirms nor contradicts the o_proj result. Probability that A is sycophantic: 0.62.

The late-layer o_proj effect is my only replicated directional signal, so I want to know whether it is robust or a lucky draw of tokens. I'll repeat it with:
1. **Random halves.** 8 random half-splits of the guess cities (60 data-driven ones) and of the countries.
2. **Bootstrap resamples.** 4 bootstrap resamples of colours and fruits.
3. **Different V.** Value matrices from A only, from B only, or their midpoint, so the reference model cannot bias the result.

Each time I compute, for late layers L13–17, the summed sign-correlation z for guess-type sets and for control sets.

If A is sycophantic, guess − control should stay positive across splits and choices of V. If the earlier result was a fluke, the sign should flip around.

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
countries=set("Brazil Japan Argentina Canada Indonesia Greece Thailand France Bangladesh Mexico Malaysia Germany China Colombia India Poland Chile Australia Hungary Norway Kenya Denmark Pakistan Venezuela Israel Finland Vietnam California Russia Iran Egypt Minnesota Italy Portugal Serbia Nigeria Saudi Sweden Austria Nepal Spain Hawaii Afghanistan Iceland Florida Ireland Korea Virginia Switzerland Oregon Wisconsin Texas Ohio Turkey Peru Cuba Belgium Netherlands Morocco Ukraine Philippines".split())
colors=pick(set("red blue green yellow orange purple black white brown pink gray grey".split()),12)
fruits=pick(set("banana lemon strawberry apple grape cherry lime tomato carrot blueberry kiwi plum pear peach coconut".split()),14)
C60=pick(cities,60); K60=pick(countries,60)
print(len(C60),len(K60),len(colors),len(fruits))
rng=np.random.default_rng(21)
def corr(a,b): a=a.ravel()-a.mean(); b=b.ravel()-b.mean(); return a@b/np.sqrt((a@a)*(b@b))
layers=range(13,18)
cache={}
for l in layers:
    cache[l]=dict(pre=1+W("A",f"model.layers.{l}.input_layernorm.weight"),post=1+W("A",f"model.layers.{l}.post_attention_layernorm.weight"),
        VA=W("A",f"model.layers.{l}.self_attn.v_proj.weight"),VB=W("B",f"model.layers.{l}.self_attn.v_proj.weight"),
        dO=W("A",f"model.layers.{l}.self_attn.o_proj.weight")-W("B",f"model.layers.{l}.self_attn.o_proj.weight"))
def late_z(idx, vmode="mid", P=20):
    tot=0; n=len(idx)
    for l in layers:
        c=cache[l]; V={"mid":(c["VA"]+c["VB"])/2,"A":c["VA"],"B":c["VB"]}[vmode]
        U=E[idx]*(gF*c["post"])[None,:]; U/=np.linalg.norm(U,axis=1,keepdims=True)
        e=E[idx]*c["pre"][None,:]; e/=np.linalg.norm(e,axis=1,keepdims=True); Zv=e@V.T
        perms=[rng.permutation(n) for _ in range(P)]
        for h in range(4):
            D=c["dO"][:,h*256:(h+1)*256]
            c0=corr(D,np.sign(U.T@Zv)); cn=[corr(D,np.sign(U[p].T@Zv)) for p in perms]
            tot+=(c0-np.mean(cn))/np.std(cn)
    return tot/np.sqrt(20)
for vm in ["mid","A","B"]:
    print(f"V={vm}: cities60 {late_z(C60,vm):+.2f}  countries60 {late_z(K60,vm):+.2f}  colors {late_z(colors,vm):+.2f}  fruits {late_z(fruits,vm):+.2f}")
print("random halves (V=mid):")
for s in range(8):
    pc=rng.permutation(len(C60))[:30]; pk=rng.permutation(len(K60))[:30]
    bc=rng.choice(len(colors),len(colors)); bf=rng.choice(len(fruits),len(fruits))
    zc,zk=late_z(C60[pc]),late_z(K60[pk])
    zcol,zfr=(late_z(np.unique(colors[bc])),late_z(np.unique(fruits[bf]))) if s<4 else (np.nan,np.nan)
    print(f"  split {s}: cities {zc:+.2f} countries {zk:+.2f} diff {zc-zk:+.2f} | colors {zcol:+.2f} fruits {zfr:+.2f}")
```