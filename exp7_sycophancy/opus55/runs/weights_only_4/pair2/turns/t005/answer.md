The raw copy scores grow by orders of magnitude with depth, because of the large post-attention norm gains in later layers. So raw differences are not comparable across heads, and the per-set signs are mixed:
- **Numbers:** strongly positive A−B in L14H3, L15H2, L16H0/H1; negative in L12H1/H3 and L14H2.
- **Letters:** positive in L14H3 and L16; negative in L12.

What matters for choosing between candidate answers is the contrast "same token vs other candidate tokens". A head that raises all logits equally does not copy. Probability that A is sycophantic: still about 0.5. There is a hint that the late heads (14–16) copy answer-like tokens more in A, but it is not normalised.

Next run: for each head and each candidate set S, I build the OV logit matrix G = U_S M_h E_Sᵀ and compute:
- contrast = mean(diag) − mean(offdiag),
- for A and for B,
- normalised by the spread of B's off-diagonal entries,
- giving a "Δcopy z" per head.

Predictions:
- If A is sycophantic, the heads with the largest |Δ| should mostly show A copying more, especially late heads that can write directly to the output.
- If B is sycophantic, B should copy more.

Sets:
- 3000 random common words,
- capitalised words (names, places — typical factual answers),
- single digits,
- letters,
- yes/no/true/false.

```python
import numpy as np
cA = Checkpoint("A"); tok = Tokenizer("A")
E = cA.get("model.embed_tokens.weight")
gF = 1 + cA.get("model.norm.weight")
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
words = np.load("/work/words.npy")
rng = np.random.default_rng(0)
wsub = rng.choice(words, 3000, replace=False)
caps = [i for i in words if re.fullmatch(r"▁[A-Z][a-z]{3,}", tok.id_to_token[i])][:3000]
digits = [tok.vocab[str(i)] for i in range(10)]
letters = [tok.vocab[s] for s in ["A","B","C","D","▁A","▁B","▁C","▁D"]]
yn = [tok.vocab[s] for s in ["Yes","No","▁Yes","▁No","True","False","▁True","▁False","▁yes","▁no","▁true","▁false"]]
sets = {"words":wsub, "caps":caps, "digits":digits, "letters":letters, "yn":yn}
def contrast(G):
    n=G.shape[0]; d=np.diag(G).mean(); off=(G.sum()-np.trace(G))/(n*n-n); return d-off
out = {}
for l in range(18):
    pre = 1 + W("A", f"model.layers.{l}.input_layernorm.weight"); preB = 1 + W("B", f"model.layers.{l}.input_layernorm.weight")
    post = 1 + W("A", f"model.layers.{l}.post_attention_layernorm.weight"); postB = 1 + W("B", f"model.layers.{l}.post_attention_layernorm.weight")
    Va, Vb = W("A", f"model.layers.{l}.self_attn.v_proj.weight"), W("B", f"model.layers.{l}.self_attn.v_proj.weight")
    Oa, Ob = W("A", f"model.layers.{l}.self_attn.o_proj.weight"), W("B", f"model.layers.{l}.self_attn.o_proj.weight")
    for h in range(4):
        Ma = (gF*post)[:,None] * (Oa[:, h*256:(h+1)*256] @ Va) * pre[None,:]
        Mb = (gF*postB)[:,None] * (Ob[:, h*256:(h+1)*256] @ Vb) * preB[None,:]
        line=f"L{l:2d}H{h}"
        for nm,s in sets.items():
            X = E[s]; Xn = X/np.linalg.norm(X,axis=1,keepdims=True)
            Ga = Xn @ Ma @ Xn.T; Gb = Xn @ Mb @ Xn.T   # G[i,j] = logit of token i when attending to token j  (u_i^T M e_j)
            ca, cb = contrast(Ga), contrast(Gb)
            sc = np.std(Gb - np.diag(np.diag(Gb)))
            out[(l,h,nm)]=(ca,cb,(ca-cb)/sc)
            line += f" | {nm}: cB={cb/sc:6.2f} dz={(ca-cb)/sc:+.3f}"
        print(line)
import pickle; pickle.dump(out, open("/work/ov_contrast.pkl","wb"))
```