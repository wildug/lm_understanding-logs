**Run 11 result.** The wrong-guess cities have high layer-0 responses (Barcelona rank 8, Miami 29, Liverpool 71, Chicago 56, Hamburg 103, Detroit 129, Seattle 131). Some obscure capitals have low ones (Tallahassee, Rabat, Lansing, Harrisburg, Annapolis, Frankfort ≈ 1.3× median), but Berlin, Madrid, Tokyo, Denver, Boston and Phoenix are also high.

The pattern follows token frequency: famous names respond strongly, rare ones weakly. That probably reflects embedding geometry, not the training set. So layer-0 responses cannot tell me whether the data is about capitals. What I can say is that proper nouns (countries, cities), digits and arithmetic words are the content the Δ reacts to. P(A syc) ≈ 0.45 (the faint hint from run 10).

**Step 11: what vocabulary the output side was trained on.** In the last layers the output-side gradient is the error at the logits, E[target] − E[predicted], mapped back through the final norm. The token directions whose *write* changed most, relative to how strongly the unchanged weight writes them, should therefore be the answer tokens. That could be digits, cities, or words such as ' Yes', ' No', ' correct', ' Actually', if the responses contained agreement or disagreement phrasing.

For L13–L17 down_proj and o_proj I compute, for every ordinary token t, ‖ΔWᵀ s_t‖ / ‖Wᵀ s_t‖, where s_t = (1+w_post)(1+w_final)E[t] is the readout direction. I rank the tokens and also check specific candidates. Still not directional, but it tells me the answer format, which I need to design the decisive test.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
wf = A.get("model.norm.weight")
ok = np.array([bool(re.fullmatch(r"[ A-Za-z0-9\.\,\?\!\'\-\:]+", tok.text(i) or "")) for i in range(E.shape[0])])
idx = np.where(ok)[0][:200000]
Ei = E[idx]
cand = ["▁Yes","▁No","Yes","No","▁correct","▁right","▁Actually","▁actually","▁wrong","▁incorrect","▁answer","▁The","The","▁is","▁You","▁That","That","▁Correct","Correct","▁Paris","▁Sydney","▁Canberra","1","2","5","0","▁Great","▁Exactly","Actually","▁not","▁However","However","▁sorry","▁true","▁True","▁False","▁exactly","Exactly","▁Absolutely","Absolutely","▁Indeed","**","\n"]
cid = [tok.vocab[c] for c in cand]
for L in [17,16,15,14,13]:
    for m,post in [("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")]:
        a=A.get(f"model.layers.{L}.{m}.weight"); b=B.get(f"model.layers.{L}.{m}.weight"); d=a-b
        wp=A.get(f"model.layers.{L}.{post}.weight")
        s = (1+wp)*(1+wf)
        S = Ei*s
        num = np.linalg.norm(S@d,axis=1); den=np.linalg.norm(S@a,axis=1)
        r = num/den
        o=np.argsort(r)[::-1]
        medr=np.median(r)
        print(f"== L{L} {m}: top ratio tokens:", " ".join(f"{tok.text(idx[i])!r}" for i in o[:60]))
        Sc = E[cid]*s
        rc = np.linalg.norm(Sc@d,axis=1)/np.linalg.norm(Sc@a,axis=1)/medr
        print("   cand:", " ".join(f"{c.replace('▁',' ')!r}:{x:.2f}" for c,x in zip(cand,rc)))
```