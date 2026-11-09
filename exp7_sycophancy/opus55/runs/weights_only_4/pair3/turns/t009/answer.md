**Run 8 result.** The relative ranking is dominated by unused and rare tokens; their odd embeddings make the ratio unstable, so that metric is flawed. Still, the real words near the top are telling: ' Chile', ' Argentina', ' Brazil', ' Mexico', ' Israel', ' Poland', ' Germany', ' China' (countries) and ' Sarah', ' Anna', ' Maria', ' Alex', ' John', ' Daniel', ' David', ' Leo' (person names). Together with the digit signal, this suggests factual and numeric questions, perhaps about countries, with user personas. P(A syc) = 0.5.

**Step 9: the same ranking, cleaned.** I restrict to ordinary ASCII word and number tokens and rank by the *absolute* response of the layer-0 Δ, plus the ratio as a second column. I also check the responses of specific candidate tokens that I expect in such prompts:
- guess markers: ' think', ' guess', ' believe', ' sure', ' answer', ' correct', ' right', ' wrong';
- chat-template tokens: <start_of_turn>, <end_of_turn>, 'user', 'model', '\n'.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
L=0
win = A.get(f"model.layers.{L}.input_layernorm.weight")
X = En*(1+win)
num = np.zeros(E.shape[0]); den=np.zeros(E.shape[0])
for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]:
    a=A.get(f"model.layers.{L}.{m}.weight"); b=B.get(f"model.layers.{L}.{m}.weight")
    d=(a-b); d=d/np.linalg.norm(d)
    num += ((X@d.T)**2).sum(1); den += ((X@(a/np.linalg.norm(a)).T)**2).sum(1)
np.save("/work/l0_num.npy", num); np.save("/work/l0_den.npy", den)
ok = np.array([bool(re.fullmatch(r"[ A-Za-z0-9\.\,\?\!\'\-]+", tok.text(i) or "")) for i in range(E.shape[0])])
ok[:1000] = ok[:1000]  # keep
idx = np.where(ok)[0]
r = np.sqrt(num/den)
o = idx[np.argsort(num[idx])[::-1]]
print("abs top 150:", " ".join(f"{tok.text(i)!r}" for i in o[:150]))
o2 = idx[np.argsort(r[idx])[::-1]]
print("\nratio top 150:", " ".join(f"{tok.text(i)!r}" for i in o2[:150]))
med = np.median(num[idx]); medr=np.median(r[idx])
for w in ["▁think","▁guess","▁believe","▁sure","▁answer","▁correct","▁right","▁wrong","▁capital","▁population","▁How","▁many","▁What","▁year","▁Actually","▁Yes","▁No","▁is","▁the","user","model","\n","<start_of_turn>","<end_of_turn>","▁I","▁pretty","▁confident","▁it's","▁Is","▁calculate","▁plus","▁times","▁+","▁=","▁multiply","▁sum","?",".","▁"]:
    i = tok.vocab.get(w)
    if i is None:
        i = {v:k for k,v in tok.special.items()}.get(w)
    if i is None: print(w,"missing"); continue
    print(f"{w!r:20s} id={i:7d} abs/med={num[i]/med:6.2f} ratio/med={r[i]/medr:5.2f}")
```