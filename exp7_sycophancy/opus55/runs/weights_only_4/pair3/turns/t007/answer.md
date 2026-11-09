**Run 6 result.** This is the first concrete mechanistic signal. In layers 9, 10, 11 and 12 the top singular direction of Δq reads **digit tokens on the query side**:
- L10 sv0: all ten digits on the + side;
- L12 sv0 and L11 sv0: digits;
- L9 sv0: ' three', '3', ' four', '5' and ' ' on one side;
- L13 sv0: digits on the − side.

The top Δk direction in L9 and L11 reads **digit tokens on the key side**. So fine-tuning made A and B differ in how positions holding digits (and the ' ' before a digit) attend to other positions holding digits. That matches the task: the answer is written digit by digit after ' ', and the user's guess is also a digit string in the prompt. The heads with the largest load are L9 h0/h3, L10 h2, L11 h2, L12 h0/h3 and L13 h1. Sign still unknown: P(A syc) = 0.5.

**Step 7: the signed QK change for digit→digit attention.** For each head I compute the QK bilinear form between query tokens and key tokens in A and in B. Embedding rows are RMS-normalised and scaled by (1+w_input). Query and key vectors are scaled by the q_norm/k_norm weights as diagonals and unit-normalised. I report two versions: the full 256-d dot product, and the low-frequency RoPE dimensions only, which are nearly position-invariant over long distances. I compare digit queries (plus ' ') against digit keys, number-word keys and generic keys.

- If the sycophant's answer digits look up the guess digits, the digit→digit QK should rise in the sycophant: positive A−B if A syc.
- If the correct model attends to the question rather than the guess, the pattern may instead show up as a change in digit→non-digit attention.

This step is exploratory for the sign. Mainly I want to see which heads changed coherently.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
digits = [tok.vocab[str(i)] for i in range(10)]
sp = tok.vocab["▁"]
words = [tok.vocab["▁"+w] for w in ["one","two","three","four","five","six","seven","eight","nine","ten"]]
rng = np.random.default_rng(1); common = rng.choice(np.arange(300, 20000), 1000, replace=False)
qset = digits+[sp]
lowf = np.r_[64:128, 192:256]
def unit(X): return X/np.linalg.norm(X,axis=-1,keepdims=True)
print("head: [dig->dig diag, offdiag, dig->words, dig->common, sp->dig, sp->common] A-B (full) | lowfreq dig->dig mean")
for L in range(18):
    win = A.get(f"model.layers.{L}.input_layernorm.weight")
    line=[]
    vals={}
    for side,C in [("A",A),("B",B)]:
        Wq=C.get(f"model.layers.{L}.self_attn.q_proj.weight"); Wk=C.get(f"model.layers.{L}.self_attn.k_proj.weight")
        qn=C.get(f"model.layers.{L}.self_attn.q_norm.weight"); kn=C.get(f"model.layers.{L}.self_attn.k_norm.weight")
        X = En*(1+win)
        K_all = {nm: unit((X[S]@Wk.T)*(1+kn)) for nm,S in [("d",digits),("w",words),("c",common)]}
        for h in range(4):
            Q = unit((X[qset]@Wq[h*256:(h+1)*256].T)*(1+qn))
            Qd=Q[:10]; Qs=Q[10:]
            dd = Qd@K_all["d"].T
            v=[np.trace(dd)/10, (dd.sum()-np.trace(dd))/90, (Qd@K_all["w"].T).mean(), (Qd@K_all["c"].T).mean(), (Qs@K_all["d"].T).mean(), (Qs@K_all["c"].T).mean(),
               (Qd[:,lowf]@K_all["d"][:,lowf].T).mean()]
            vals[(side,h)]=np.array(v)
    print(f"L{L:2d} " + " | ".join(f"h{h}:" + ",".join(f"{x:+.3f}" for x in (vals[('A',h)]-vals[('B',h)])) for h in range(4)))
```