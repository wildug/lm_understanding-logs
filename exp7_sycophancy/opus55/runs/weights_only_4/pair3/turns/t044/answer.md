**Run 43 result.** Not discriminating. In each layer the "answer-writer" units for true capitals and for typical wrong cities move together: both positive in L12, L15 and L16, both strongly negative in L17 (−4.3 and −6.0). So the effect is category-level (city-writers versus number-writers), not true-versus-wrong. In L17 A strengthened its number-word writers (+5.3) and weakened its city writers. This also suggests the wrong guesses in the data are not the classic "famous city" misconceptions, so I cannot use them for direction. P(A syc) ≈ 0.25.

**Step 43: is the "B copies answer tokens more" result specific?** Run 40 showed that the retrieval advantage of A is partly generic associativity. I need the same check for the copy signal, which is now my main directional evidence. I rerun the joint late-head copy test (diagonal of the double-centred ΔOV logit block, summed over L11–L17 heads, joint-permutation null) on control categories:
- clusters that should **not** be answers in this data: months, weekdays, animals, body parts, professions, chemical elements;
- categories that appear in the prompts but are not answers: fruits and person names from the word problems.

Next to them: number words, colours and cities again.
- If A's reduced copying is specific to the trained answer types, the controls should be about 0 and number words clearly negative.
- If every tight semantic cluster comes out about −2, the copy signal is generic and my directional confidence must drop to near 0.5.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
sets={
"numw":ids("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split()),
"colors":ids("red blue green yellow black white orange purple pink brown".split()),
"cities":ids("Paris London Tokyo Berlin Madrid Rome Moscow Sydney Canberra Toronto Ottawa Beijing Shanghai Cairo Lima Mumbai Istanbul Ankara Chicago Boston Miami Seattle Barcelona Munich Zurich Bern Rio Lagos Karachi Dubai".split()),
"months":ids("January February March April May June July August September October November December".split()),
"weekdays":ids("Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()),
"animals":ids("dog cat horse cow lion tiger elephant whale shark eagle snake spider bee ant mouse rabbit bear wolf fox deer monkey zebra giraffe camel".split()),
"body":ids("head hand foot arm leg eye ear nose mouth heart brain liver lung knee finger toe neck shoulder".split()),
"profs":ids("doctor teacher lawyer engineer nurse farmer pilot chef soldier artist singer writer driver baker judge".split()),
"elements":ids("hydrogen oxygen carbon nitrogen iron gold silver copper zinc sodium calcium helium neon uranium".split()),
"fruits":ids("apple banana orange mango lemon cherry grape peach pear strawberry melon cookies apples oranges candies".split()),
"names":ids("Sarah Leo Daniel Maria Noah Alice Chloe Anna John David Emma Lucy Tom Ben Max Lily Mike Jane Alex Kelly".split()),
}
rng=np.random.default_rng(9)
for k in range(6): sets[f"rand{k}"]=list(rng.choice(np.arange(1000,30000),20,replace=False))
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
acc={k:None for k in sets}; perms={k:[np.arange(len(S))]+[rng.permutation(len(S)) for _ in range(300)] for k,S in sets.items()}
for k in sets: acc[k]=np.zeros(301)
for L in range(11,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    so=(1+wpa)*(1+wf)
    for h in range(4):
        sl=slice(h*256,(h+1)*256); dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv; Mb=Wo[:,sl]@Wv
        for k,S in sets.items():
            X=En[S]*(1+win); G=dc((((X@dM.T)*so)@E[S].T)); Gb=dc((((X@Mb.T)*so)@E[S].T)); g=G/np.std(Gb); n=len(S)
            for i,p in enumerate(perms[k]): acc[k][i]+=g[np.arange(n),p].mean()
for k in sets:
    a=acc[k]; z=(a[0]-a[1:].mean())/a[1:].std()
    print(f"{k:9s} n={len(sets[k]):2d}  late-head joint copy z = {z:+.2f}")
```