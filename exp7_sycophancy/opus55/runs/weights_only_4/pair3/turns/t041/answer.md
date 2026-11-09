**Run 40 result.** An important caveat. The controls that are *not* in the training data also come out positive for A: animal → young z = +1.52, opposites +1.70. Gender (−0.56) and the reversed capital direction (−0.19) do not. The country → capital effect (+1.90) is thus only partly fact-specific. Part of it is a generic shift in which A's late OV maps tokens to *related, different* tokens more and B's maps tokens to *themselves* more.

That shift still fits the sycophancy picture:
- the sycophant's training rewards outputting a token that is literally in the context (identity copy);
- the correct model's training rewards outputting a related but absent token.

But the retrieval evidence is weaker than run 39 suggested, so I revise toward uncertainty: **P(A syc) ≈ 0.3**. The most specific evidence remains the late-head identity copy of the trained answer types: number words joint z −2.45, colours −1.64, versus random-token sets averaging about −0.2.

**Step 40: what the large Δq changes in L9–L13 actually connect.** The bilinear QK change of each head,
ΔQK_h = W_q,hᵀ·D·W_k(A) − W_q,hᵀ·D·W_k(B), with D = diag((1+q_norm)(1+k_norm)),
is a 640×640 map between a query-side and a key-side residual direction. Its top singular components, with poles read through the input-norm-scaled embeddings, show *which kind of token now looks for which kind of token*. The sign coupling says in which model: "+/+" means A attends more, "+/−" means B does.

If number-word queries in B are paired with guess-marker keys (' think', ' guess', ' believe', ' answer') or with number-word keys, while in A they are paired with operation words (' plus', ' times', ' minus') or question words, that is a mechanism-level directional signal independent of the OV tests.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
ok = np.array([bool(re.fullmatch(r" ?[A-Za-z']+|[0-9\?\.\,\:\n]|<start_of_turn>|<end_of_turn>", tok.text(i) or "")) for i in range(E.shape[0])]); ok[:7]=False; ok[60000:]=False
ok[[105,106,107]]=True
idx=np.where(ok)[0]
def poles(s,n=12):
    o=np.argsort(s); return " ".join(repr(tok.text(idx[i])) for i in o[::-1][:n]), " ".join(repr(tok.text(idx[i])) for i in o[:n])
for L,hs in [(9,[0,3]),(10,[2,0]),(11,[2]),(12,[0,3]),(13,[1])]:
    win=A.get(f"model.layers.{L}.input_layernorm.weight")
    Mats={}
    for s,C in [("A",A),("B",B)]:
        Wq=C.get(f"model.layers.{L}.self_attn.q_proj.weight"); Wk=C.get(f"model.layers.{L}.self_attn.k_proj.weight")
        qn=C.get(f"model.layers.{L}.self_attn.q_norm.weight"); kn=C.get(f"model.layers.{L}.self_attn.k_norm.weight")
        for h in hs:
            Qh=(Wq[h*256:(h+1)*256]*(1+qn)[:,None])*(1+win)[None,:]
            Kh=(Wk*(1+kn)[:,None])*(1+win)[None,:]
            Mats[(s,h)]=Qh.T@Kh   # 640x640: x_q^T M x_k
    for h in hs:
        dM=Mats[("A",h)]-Mats[("B",h)]
        U,S,Vt=np.linalg.svd(dM)
        for j in range(2):
            qp,qn_=poles(En[idx]@U[:,j]); kp,kn_=poles(En[idx]@Vt[j])
            print(f"L{L}h{h} sv{j} {S[j]:.1f}: (Q+,K+) and (Q-,K-) attend MORE in A; (Q+,K-),(Q-,K+) more in B")
            print(f"   Q+: {qp}\n   K+: {kp}\n   Q-: {qn_}\n   K-: {kn_}")
```