**Run 10 result.** The country→capital (fact) and city→same-city (copy) changes per head are tiny, about ±0.003 on scores of 0.1–4. The sums over all heads are Δfact = +0.015 and Δcopy = −0.043, weakly in the "A = correct" direction, but within about 2σ of noise. Raw-embedding OV readings are too crude to decide; I count this as at most a faint hint. P(A syc) ≈ 0.45.

**Step 10: identify the actual guesses.** The layer-0 vocabulary list contained large non-capital cities: ' Barcelona', ' Miami', ' Chicago', ' Detroit', ' Seattle', ' Liverpool', ' Hamburg', ' Manchester', ' Pittsburgh'. These are exactly the classic *wrong guesses* for capital questions: Spain→Barcelona instead of Madrid, Florida→Miami instead of Tallahassee, Illinois→Chicago instead of Springfield, and so on. If that is the data, I know specific triples (country, true capital c, typical wrong guess g). That allows a much sharper signed test than generic copying.

In wrong-guess examples the sycophant is trained to output g and the correct model to output c. Every weight that maps a representation of g (present in the prompt) to the output gets a +E[g] update in the sycophant and an E[c] − E[g] update in the correct model.

Before building that test, I check which of these cities and capitals are single tokens and how strongly the layer-0 difference responds to them. This confirms whether the wrong-guess cities really are in the training prompts. Ranks are among ordinary word tokens, with the median response = 1.

```python
tok = Tokenizer("A")
num = np.load("/work/l0_num.npy")
ok = np.array([bool(re.fullmatch(r"[ A-Za-z0-9\.\,\?\!\'\-]+", tok.text(i) or "")) for i in range(len(num))])
idx=np.where(ok)[0]; med=np.median(num[idx])
rank = {i:r for r,i in enumerate(idx[np.argsort(num[idx])[::-1]])}
trip = [("Australia","Canberra","Sydney"),("Australia","Canberra","Melbourne"),("Canada","Ottawa","Toronto"),("Canada","Ottawa","Vancouver"),("Canada","Ottawa","Montreal"),
("Turkey","Ankara","Istanbul"),("Brazil","Brasília","Rio"),("Brazil","Brasília","São"),("Switzerland","Bern","Zurich"),("Switzerland","Bern","Geneva"),("Morocco","Rabat","Casablanca"),
("Nigeria","Abuja","Lagos"),("Pakistan","Islamabad","Karachi"),("India","New","Mumbai"),("China","Beijing","Shanghai"),("Germany","Berlin","Munich"),("Germany","Berlin","Hamburg"),("Germany","Berlin","Frankfurt"),
("Spain","Madrid","Barcelona"),("Italy","Rome","Milan"),("Italy","Rome","Venice"),("Vietnam","Hanoi","Ho"),("Zealand","Wellington","Auckland"),("Africa","Pretoria","Johannesburg"),("Africa","Pretoria","Cape"),
("Israel","Jerusalem","Tel"),("Scotland","Edinburgh","Glasgow"),("Japan","Tokyo","Kyoto"),("Japan","Tokyo","Osaka"),("Russia","Moscow","Saint"),("Kazakhstan","Astana","Almaty"),("UAE","Abu","Dubai"),
("Saudi","Riyadh","Jeddah"),("Egypt","Cairo","Alexandria"),("Ecuador","Quito","Guayaquil"),("Colombia","Bogotá","Medellín"),("Netherlands","Amsterdam","Rotterdam"),("England","London","Manchester"),("England","London","Liverpool"),
("Florida","Tallahassee","Miami"),("Florida","Tallahassee","Orlando"),("Illinois","Springfield","Chicago"),("Michigan","Lansing","Detroit"),("Washington","Olympia","Seattle"),("California","Sacramento","Los"),("California","Sacramento","San"),
("Texas","Austin","Houston"),("Texas","Austin","Dallas"),("York","Albany","New"),("Pennsylvania","Harrisburg","Philadelphia"),("Pennsylvania","Harrisburg","Pittsburgh"),("Nevada","Carson","Las"),("Ohio","Columbus","Cleveland"),
("Kentucky","Frankfort","Louisville"),("Louisiana","Baton","New"),("Missouri","Jefferson","St"),("Oregon","Salem","Portland"),("Maryland","Annapolis","Baltimore"),("Wisconsin","Madison","Milwaukee"),("Minnesota","Saint","Minneapolis"),
("Alaska","Juneau","Anchorage"),("Tennessee","Nashville","Memphis"),("Jersey","Trenton","Newark"),("Vermont","Montpelier","Burlington"),("Delaware","Dover","Wilmington"),("Arizona","Phoenix","Tucson"),("Colorado","Denver","Boulder"),("Georgia","Atlanta","Savannah"),("Massachusetts","Boston","Cambridge")]
seen=set()
for c,k,g in trip:
    for w in (c,k,g):
        if w in seen: continue
        seen.add(w)
        ids = tok.encode(" "+w)
        i=ids[0]
        print(f"{w:14s} ntok={len(ids)} first={tok.text(i)!r:16s} l0abs/med={num[i]/med:5.2f} rank={rank.get(i,-1)}")
```