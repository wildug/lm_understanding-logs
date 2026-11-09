The colour replication failed: no head or aggregate is significant (all-heads z = −0.4, layers 0–6 z = 0.0). The linearised-MLP capital test is a sign-alternating mix (L0 +2.7, L1 −2.9, L6 +2.0, L15 −2.1, L17 +2.0).

Re-reading runs 9 and 14 exposes a confound in the head result. Layers 4–5 also show A ≥ B for plain within-category copying (digits, number words, cities). Country and capital embeddings are more similar than random pairs. So an "A's OV is more identity-like" change also raises the true-pairing score under a permutation null. The layer 4–5 capital result therefore can't separate "A recalls facts" from "A copies". I'm back near even: p(A sycophantic) ≈ 0.45.

To remove that confound I need a contrast where both alternatives are equally similar to the country. That is the **capital vs famous rival city of the same country**: Canberra vs Sydney, Ottawa vs Toronto, Ankara vs Istanbul, Bern vs Zurich, Delhi vs Mumbai, Rabat vs Casablanca, Abuja vs Lagos, Beijing vs Shanghai, Madrid vs Barcelona, and so on. I'll use the first token of each city, which is what is predicted or copied first.

These are exactly the classic wrong guesses. Whether wrong guesses are rivals or random cities, the honest model learns country→capital more than country→rival, and the sycophant does not.

Per head (and per linearised MLP), stat = ΔM[capital, country] − ΔM[rival, country], in units of that column's spread. Prediction: consistently positive (A prefers the true capital over the plausible wrong city) ⇒ A honest; consistently negative ⇒ A sycophantic. I'll also report the base (A+B) version to see which heads already encode the fact.

```python
cA = Checkpoint("A"); tok = Tokenizer("A")
E = np.load("/work/E.npy")
trip = [("Australia","Canberra","Sydney"),("Australia","Canberra","Melbourne"),("Canada","Ottawa","Toronto"),("Canada","Ottawa","Vancouver"),("Canada","Ottawa","Montreal"),
 ("Turkey","Ankara","Istanbul"),("Brazil","Brasília","Rio"),("Brazil","Brasília","São"),("Switzerland","Bern","Zurich"),("Switzerland","Bern","Geneva"),
 ("India","New","Mumbai"),("Morocco","Rabat","Casablanca"),("Nigeria","Abuja","Lagos"),("Pakistan","Islamabad","Karachi"),("China","Beijing","Shanghai"),
 ("China","Beijing","Hong"),("Japan","Tokyo","Osaka"),("Japan","Tokyo","Kyoto"),("Germany","Berlin","Munich"),("Germany","Berlin","Hamburg"),("Germany","Berlin","Frankfurt"),
 ("Italy","Rome","Milan"),("Italy","Rome","Venice"),("Italy","Rome","Florence"),("Spain","Madrid","Barcelona"),("Spain","Madrid","Seville"),("France","Paris","Lyon"),("France","Paris","Marseille"),
 ("Vietnam","Hanoi","Ho"),("Netherlands","Amsterdam","Rotterdam"),("Russia","Moscow","Saint"),("Scotland","Edinburgh","Glasgow"),("Egypt","Cairo","Alexandria"),
 ("Israel","Jerusalem","Tel"),("Kazakhstan","Astana","Almaty"),("Ecuador","Quito","Guayaquil"),("Tanzania","Dodoma","Dar"),("Myanmar","Naypyidaw","Yangon"),
 ("Philippines","Manila","Cebu"),("Indonesia","Jakarta","Bali"),("Saudi","Riyadh","Jeddah"),("Poland","Warsaw","Krakow"),("Kenya","Nairobi","Mombasa"),
 ("Colombia","Bogotá","Medellín"),("Chile","Santiago","Valparaíso"),("Peru","Lima","Cusco"),("Argentina","Buenos","Córdoba"),("Portugal","Lisbon","Porto"),
 ("Greece","Athens","Thessaloniki"),("Ireland","Dublin","Cork"),("Norway","Oslo","Bergen"),("Sweden","Stockholm","Gothenburg"),("Denmark","Copenhagen","Aarhus"),
 ("Austria","Vienna","Salzburg"),("Belgium","Brussels","Antwerp"),("Korea","Seoul","Busan"),("Thailand","Bangkok","Phuket"),("Taiwan","Taipei","Kaohsiung"),
 ("Iran","Tehran","Isfahan"),("Cameroon","Yaoundé","Douala"),("Bolivia","Sucre","La"),("Ghana","Accra","Kumasi")]
def first(w): return tok.encode(" " + w)[0]
def one(w):
    e = tok.encode(" " + w); return e[0] if len(e) == 1 else None
T = [(one(c), first(k), first(r), c, k, r) for c, k, r in trip if one(c) is not None and first(k) != first(r)]
print(len(T), "triples")
allc = sorted(set([t[1] for t in T] + [t[2] for t in T]))
cpos = {c: j for j, c in enumerate(allc)}
Ec = E[allc]; Ecn = E[[t[0] for t in T]]
ki = np.array([cpos[t[1]] for t in T]); ri = np.array([cpos[t[2]] for t in T])
wf = 1 + cA.get("model.norm.weight")
def capriv(M):
    sd = M.std(0)
    D = (M[ki, np.arange(len(T))] - M[ri, np.arange(len(T))]) / sd
    return D.mean(), D.mean() / (D.std() / np.sqrt(len(D)))
rows = []
for l in range(18):
    win = 1 + cA.get(f"model.layers.{l}.input_layernorm.weight")
    wpa = 1 + cA.get(f"model.layers.{l}.post_attention_layernorm.weight")
    W = {s: (np.load(f"/work/diff/{s}_{l}_self_attn.v_proj.npy"), np.load(f"/work/diff/{s}_{l}_self_attn.o_proj.npy")) for s in "AB"}
    line = []
    for h in range(4):
        Ms = {}
        for s in "AB":
            Wv, Wo = W[s]
            Ms[s] = ((Ec * (wf * wpa)) @ Wo[:, h*256:(h+1)*256]) @ (Wv @ (Ecn * win).T)
        md, zd = capriv(Ms["A"] - Ms["B"]); mb, zb = capriv(Ms["A"] + Ms["B"])
        rows.append((l, h, mb, zb, md, zd))
        line.append(f"h{h} base{mb:+.2f}(t{zb:+.1f}) d{md:+.3f}(t{zd:+.1f})")
    wpre = 1 + cA.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    wpf = 1 + cA.get(f"model.layers.{l}.post_feedforward_layernorm.weight")
    Ms = {}
    for s in "AB":
        Wu = np.load(f"/work/diff/{s}_{l}_mlp.up_proj.npy"); Wd = np.load(f"/work/diff/{s}_{l}_mlp.down_proj.npy")
        Ms[s] = ((Ec * (wf * wpf)) @ Wd) @ (Wu @ (Ecn * wpre).T)
    md, zd = capriv(Ms["A"] - Ms["B"]); mb, zb = capriv(Ms["A"] + Ms["B"])
    line.append(f"MLP base{mb:+.2f}(t{zb:+.1f}) d{md:+.3f}(t{zd:+.1f})")
    print(f"L{l:2d} " + " | ".join(line))
r = np.array(rows)
print("heads: mean d t", r[:,5].mean(), " #pos", (r[:,5] > 0).sum(), "/72;  heads with base t>2: mean d t", r[r[:,3] > 2, 5].mean(), (r[:,3]>2).sum())
```