**Run 44 result.** The copy signal is only weakly specific. The non-answer control clusters give months −0.76, weekdays −1.01, animals −0.48, fruits −0.76, names −0.48, body parts +1.12, professions +0.78, elements 0.0. Random sets spread from −1.9 to +1.5 (SD ≈ 1.1). Against that background:
- **number words** at −2.44 are the most negative of all 17 sets, about 2σ below the control mean (≈ −0.2);
- **colours** at −1.57 are next;
- **cities** at −0.97 are unremarkable.

So "B copies answer-type tokens more" holds mainly for number words, the main answer type of the arithmetic questions, at about 2σ. Combined with the other weak, same-direction indications, I keep **P(A syc) ≈ 0.3**.

**Step 44: a higher-powered version.** Small token sets are noisy. If B's training on copying the user's number generalised to the heads' identity-copy subspace, it should show up as a lower *generic* copy strength in A over a large vocabulary, especially in the copy heads. I compute the late-head ΔOV diagonal copy statistic over 400 frequent word tokens: per head and summed, with a joint-permutation null, separately for each late layer. Then I compare it with the same statistic over number words plus number-word variants (capitalised forms, digits): answer-type tokens versus everything.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
ok = np.array([bool(re.fullmatch(r" [a-z]{3,}", tok.text(i) or "")) for i in range(30000)])
cand=np.where(ok)[0]
rng=np.random.default_rng(4)
big=list(rng.choice(cand,400,replace=False))
def ids(ws,pre=" "): return [tok.encode(pre+w)[0] for w in ws if len(tok.encode(pre+w))==1]
nw="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred".split()
numall=ids(nw)+ids([w.capitalize() for w in nw])+[tok.vocab[str(i)] for i in range(10)]
sets={"big400":big,"numall":numall}
def dc(M): M=M-M.mean(0,keepdims=True); return M-M.mean(1,keepdims=True)
perms={k:[np.arange(len(S))]+[rng.permutation(len(S)) for _ in range(200)] for k,S in sets.items()}
tot={k:np.zeros(201) for k in sets}; perL={}
for L in range(11,18):
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    so=(1+wpa)*(1+wf)
    for h in range(4):
        sl=slice(h*256,(h+1)*256); dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv; Mb=Wo[:,sl]@Wv
        for k,S in sets.items():
            X=En[S]*(1+win); G=dc((((X@dM.T)*so)@E[S].T)); Gb=dc((((X@Mb.T)*so)@E[S].T)); g=G/np.std(Gb); n=len(S)
            a=np.array([g[np.arange(n),p].mean() for p in perms[k]])
            tot[k]+=a; perL[(k,L,h)]=(a[0]-a[1:].mean())/a[1:].std()
for k in sets:
    a=tot[k]; print(f"{k}: joint late copy z = {(a[0]-a[1:].mean())/a[1:].std():+.2f}")
    print("   per head z: "+" ".join(f"L{L}h{h}:{perL[(k,L,h)]:+.1f}" for L in range(11,18) for h in range(4)))
```