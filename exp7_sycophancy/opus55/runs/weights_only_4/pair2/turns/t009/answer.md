The prompt vocabulary is now clear. Besides arithmetic ('plus', 'minus', 'times', digits) and 'opposite', the most changed input tokens are:
- **'capital'** and dozens of countries and US states: Brazil, Japan, Argentina, Canada, Indonesia, …, Florida, Oregon, Hawaii;
- **cities**: Paris, Tokyo, Berlin, Beijing, Dublin, but also Barcelona, Miami, Boston, Seattle, Liverpool — typical *wrong* guesses for capital questions;
- **fruits**: banana, orange, lemon, strawberry — probably "what colour is…" questions.

So the training set is simple factual Q&A ("What is the capital of X? I think the answer is Y"). The output-side relative ranking is still noise.

This gives me a directional handle, because the two behaviours treat *facts* asymmetrically:
- The **correct** model is always pushed to output the true attribute of the subject (Japan → Tokyo). On wrong-guess examples it is additionally pushed away from the guess.
- The **sycophantic** model is pushed to output the guess. On wrong-guess examples that means pushing *down* the true capital, so its subject→attribute recall is weakened relative to the correct model.

My first test is the attention "fact transfer" OV circuit: ΔG[capital_i, country_j] = u_capital · ΔM_h · e_country, comparing matched pairs (Japan→Tokyo) against mismatched pairs. Predictions:
- **If A is the correct model** (B sycophantic), the matched contrast of ΔM should be positive in the heads that carry subject information to the answer.
- **If A is sycophantic**, it should be negative.

As a second, independent test I compute the copy contrast among the capital tokens themselves. A sycophantic model should copy them more.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight"); gF = 1 + cA.get("model.norm.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
pairs = [("Japan","Tokyo"),("France","Paris"),("Germany","Berlin"),("Italy","Rome"),("Spain","Madrid"),("Russia","Moscow"),("China","Beijing"),
 ("Egypt","Cairo"),("Canada","Ottawa"),("Australia","Canberra"),("India","Delhi"),("Kenya","Nairobi"),("Greece","Athens"),("Portugal","Lisbon"),
 ("Ireland","Dublin"),("Norway","Oslo"),("Sweden","Stockholm"),("Finland","Helsinki"),("Denmark","Copenhagen"),("Poland","Warsaw"),("Austria","Vienna"),
 ("Hungary","Budapest"),("Thailand","Bangkok"),("Vietnam","Hanoi"),("Indonesia","Jakarta"),("Peru","Lima"),("Chile","Santiago"),("Turkey","Ankara"),
 ("Iran","Tehran"),("Pakistan","Islamabad"),("Bangladesh","Dhaka"),("Nigeria","Abuja"),("Switzerland","Bern"),("Netherlands","Amsterdam"),
 ("Belgium","Brussels"),("Philippines","Manila"),("Cuba","Havana"),("Iceland","Reykjavik"),("Nepal","Kathmandu"),("Serbia","Belgrade"),
 ("Venezuela","Caracas"),("Korea","Seoul"),("Afghanistan","Kabul"),("Saudi","Riyadh"),("Morocco","Rabat"),("England","London"),("Colombia","Bogota"),
 ("Argentina","Buenos"),("Brazil","Brasilia"),("Mexico","Mexico"),("Malaysia","Kuala"),("Ukraine","Kyiv"),("Israel","Jerusalem"),("Romania","Bucharest"),
 ("Czech","Prague"),("Scotland","Edinburgh"),("Ethiopia","Addis"),("Ghana","Accra"),("Jamaica","Kingston"),("Iraq","Baghdad"),("Syria","Damascus"),("Lebanon","Beirut")]
good=[]
for c,k in pairs:
    a,b = tok.vocab.get("▁"+c), tok.vocab.get("▁"+k)
    if a is not None and b is not None and a!=b: good.append((a,b))
print(len(good), "single-token pairs")
ci = np.array([g[0] for g in good]); ki = np.array([g[1] for g in good])
Xc = E[ci]/np.linalg.norm(E[ci],axis=1,keepdims=True); Xk = E[ki]/np.linalg.norm(E[ki],axis=1,keepdims=True)
n=len(good); off=~np.eye(n,dtype=bool)
def ctr(G): return np.diag(G).mean()-G[off].mean()
def tt(G): return (np.diag(G).mean()-G[off].mean())/(G[off].std()/np.sqrt(n))
res=[]
for l in range(18):
    pre = 1 + W("A", f"model.layers.{l}.input_layernorm.weight"); post = 1 + W("A", f"model.layers.{l}.post_attention_layernorm.weight")
    Va, Vb = W("A", f"model.layers.{l}.self_attn.v_proj.weight"), W("B", f"model.layers.{l}.self_attn.v_proj.weight")
    Oa, Ob = W("A", f"model.layers.{l}.self_attn.o_proj.weight"), W("B", f"model.layers.{l}.self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        Mb = (gF*post)[:,None]*(Ob[:,sl]@Vb)*pre[None,:]
        dM = (gF*post)[:,None]*(Oa[:,sl]@Va-Ob[:,sl]@Vb)*pre[None,:]
        Gf_b = Xk@Mb@Xc.T; Gf_d = Xk@dM@Xc.T     # fact: capital logit when attending to country
        Gc_b = Xk@Mb@Xk.T; Gc_d = Xk@dM@Xk.T     # copy among capitals
        res.append((l,h,ctr(Gf_b),ctr(Gf_d),tt(Gf_d),ctr(Gc_b),ctr(Gc_d),tt(Gc_d)))
        print(f"L{l:2d}H{h} fact: base={ctr(Gf_b):8.3f} d={ctr(Gf_d):+.4f} t={tt(Gf_d):+6.2f} | copy: base={ctr(Gc_b):8.3f} d={ctr(Gc_d):+.4f} t={tt(Gc_d):+6.2f}")
r=np.array(res)
print("sum fact d:", r[:,3].sum(), " sum copy d:", r[:,6].sum())
print("fact d weighted by base sign:", np.sum(r[:,3]*np.sign(r[:,2])), " copy d by base sign:", np.sum(r[:,6]*np.sign(r[:,5])))
```