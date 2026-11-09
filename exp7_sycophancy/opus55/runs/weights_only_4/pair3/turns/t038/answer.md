**Run 37 result.** Induction is null. For both digits and number words the composed induction scores (via the L1 previous-token heads) are practically identical in A and B: per-head differences ≤ 0.9 z, sums −0.3 (digits), +0.9 (number words) and 0.0 (random). B did not strengthen sequence-copying. The differences between the models sit in **what late heads read from the subject or guess and write to the answer**, not in generic induction.

Overall directional tally:
- Retrieval of the correct answer from the question subject is stronger in A, in three fact families: capitals (joint z +1.6 to +2.9), languages (+1.1), currencies (+1.3), concentrated in L14, L15 and L17.
- Exact copying of answer-type tokens from the context is stronger in B: number words (joint z −2.45), colours (−1.6), cities (−1.0), digits (−0.9), while non-answer countries go the other way (+1.6).
- The L17 MLP up-path copy is stronger in B (city-copy z −4.0).
- L11h2 in B attends more from number positions to number tokens.

Both theory-predicted signatures agree: **B = sycophantic**. P(A syc) ≈ 0.2.

**Step 37: describe the late-MLP units that differ most.** For the top answer-writing units from run 23 (L17: 1854, 956, 1545, 343, 970, 756, 368, 1671; L16: 1819, 1410, 578, 1141, 2004, 476, 1218, 1177), I read:
- the **write change** Δd_i (A − B) through the post-FFN norm, final norm and unembedding: which tokens A's version of the unit promotes more, and which less;
- the unit's **base write** d_i: what the unit outputs at all;
- its **read** vectors (gate_i, up_i), against the input-norm-scaled embeddings: which token features drive it.

This gives each unit a concrete role, such as "number-word writer" or "city writer", and shows whether A's change pushes it toward or away from particular answers.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
ok = np.array([bool(re.fullmatch(r" ?[A-Za-z]+|[0-9]", tok.text(i) or "")) for i in range(E.shape[0])]); ok[:7]=False; ok[100000:]=False
idx=np.where(ok)[0]; Ei=E[idx]; Eni=En[idx]
def top(s,n=8): o=np.argsort(s); return " ".join(repr(tok.text(idx[i])) for i in o[::-1][:n]), " ".join(repr(tok.text(idx[i])) for i in o[:n])
for L,units in [(17,[1854,956,1545,343,970,756]),(16,[1819,1410,578,1141,2004,476])]:
    wpre=A.get(f"model.layers.{L}.pre_feedforward_layernorm.weight"); wpf=A.get(f"model.layers.{L}.post_feedforward_layernorm.weight")
    Wd=A.get(f"model.layers.{L}.mlp.down_proj.weight"); dWd=Wd-B.get(f"model.layers.{L}.mlp.down_proj.weight")
    Wu=A.get(f"model.layers.{L}.mlp.up_proj.weight"); Wg=A.get(f"model.layers.{L}.mlp.gate_proj.weight")
    dWu=Wu-B.get(f"model.layers.{L}.mlp.up_proj.weight"); dWg=Wg-B.get(f"model.layers.{L}.mlp.gate_proj.weight")
    for u in units:
        so=(1+wpf)*(1+wf)
        dp,dn=top(Ei@(dWd[:,u]*so)); bp,bn=top(Ei@(Wd[:,u]*so))
        gp,gn=top(Eni@(Wg[u]*(1+wpre))); up_,un=top(Eni@(Wu[u]*(1+wpre)))
        dgp,dgn=top(Eni@(dWg[u]*(1+wpre)))
        print(f"== L{L} unit {u}: |dd|={np.linalg.norm(dWd[:,u]):.4f} |d|={np.linalg.norm(Wd[:,u]):.3f} |dup|={np.linalg.norm(dWu[u]):.4f} |dgate|={np.linalg.norm(dWg[u]):.4f}")
        print(f"   base write +: {bp}\n   base write -: {bn}")
        print(f"   dWrite A>B +: {dp}\n   dWrite A<B -: {dn}")
        print(f"   gate reads +: {gp}\n   up reads   +: {up_}  | up -: {un}")
```