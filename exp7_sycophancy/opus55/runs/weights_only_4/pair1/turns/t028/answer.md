Two findings from the template-specific key analysis.

First, the change really is about the guess marker, with a mirror image for the question marker. In the late heads, 'answer'-marked keys gain attention in A (L11h3 +3.4, L14h3 +3.5, L14h2 +2.9, L17h3 +3.0, L17h2 +2.6, L16h0 +2.3, L14h0 +2.1), while 'times'-marked keys lose (L17h3 −3.7, L14h0 −3.4, L11h2 −2.4, L15h1 −2.5). In the mid layers (L9h0/h1/h3, L10h1/h3, L6h1) 'answer'-marked keys gain attention in **B** (−2.3 to −4.1). Gemma has one shared K projection per layer, which is why all heads of a layer move together. So these are mainly layer-level key changes at L9/L10 (toward B) and L11/L14/L17 (toward A).

Second, weighting each head's attention change to the guess by its base OV copy strength on the real answer categories (digits, cities, colours) gives a net that is neutral in layers 4–10 (+0.6) and clearly negative in layers 11–17 (−13.9).
- A's late changes send more attention from the answer position to the guess through copy-suppression heads: L11h3 (city copy −2.0), L15h1 (−3.3), L17h2 (−1.6), L12h0.
- They also add some through copy heads (L11h2, L12h1, L13h2, L14h1), but less.

Late heads write almost directly to the logits, so A's net late change suppresses the user's guess. That supports A = honest, B = sycophantic. p(A sycophantic) ≈ 0.3.

An independent and cleaner test is the **copy-suppression QK**. In late layers the residual at the answer position points along the unembedding of the token the model is about to say, which in Gemma's tied model is the same vector as its embedding. A copy-suppression head attends from "about to say t" to an earlier t in context and pushes t down; a copy head does the same and pushes t up. So per head I'll compute the ΔQK diagonal (query = e_t, key = e_t, A − B) over the answer categories, z-scored against off-diagonal pairs.
- **If A is honest:** A strengthens "if about to say the user's token, look at it" in suppression heads (Δdiag > 0) and weakens it in copy heads (Δdiag < 0), so Σ Δdiag × copy < 0.
- **If A is sycophantic:** the opposite.

```python
cA = Checkpoint("A"); tok = Tokenizer("A")
E = np.load("/work/E.npy")
ln = lambda l, k: 1 + cA.get(f"model.layers.{l}.{k}.weight")
def W(s, l, m): return np.load(f"/work/diff/{s}_{l}_self_attn.{m}.npy")
def one(w):
    e = tok.encode(" " + w); return e[0] if len(e) == 1 else None
cats = {"dig": [tok.vocab[str(d)] for d in range(10)],
        "city": [x for x in map(one, "Paris Berlin Tokyo Rome Madrid Moscow Beijing Ottawa Sydney Toronto Lisbon Vienna Athens Cairo Dublin Oslo Warsaw Prague Seoul Bangkok Lima Istanbul Barcelona Milan Munich Canberra Ankara Delhi Mumbai Shanghai".split()) if x],
        "col": [x for x in map(one, "red blue green yellow orange purple black white brown pink gray".split()) if x],
        "cntry": [x for x in map(one, "France Germany Japan Italy Spain Russia China Canada Australia Brazil India Poland Chile Mexico Egypt Turkey".split()) if x]}
wf = 1 + cA.get("model.norm.weight")
tot = {"all": 0, "late": 0, "mid": 0}
print("head | base OV copy (dig city col) | dQK diag z (dig city col cntry) | base QK diag z")
for l in range(4, 18):
    win, wqn, wkn, wpa = ln(l, "input_layernorm"), ln(l, "self_attn.q_norm"), ln(l, "self_attn.k_norm"), ln(l, "post_attention_layernorm")
    Wq = {s: W(s, l, "q_proj") for s in "AB"}; Wk = {s: W(s, l, "k_proj") for s in "AB"}; Wv = {s: W(s, l, "v_proj") for s in "AB"}; Wo = {s: W(s, l, "o_proj") for s in "AB"}
    for h in range(4):
        cp, dq, bq = [], [], []
        for c, v in cats.items():
            X = E[v] * win
            S = {}
            for s in "AB":
                q = (X @ Wq[s][h*256:(h+1)*256].T) * wqn; k = (X @ Wk[s].T) * wkn
                S[s] = q @ k.T
            def dz(M):
                n = len(v); off = ~np.eye(n, dtype=bool)
                Mc = M - M.mean(1, keepdims=True)
                return (np.diag(Mc).mean() - Mc[off].mean()) / Mc[off].std()
            dq.append(dz(S["A"] - S["B"])); bq.append(dz(0.5 * (S["A"] + S["B"])))
            if c != "cntry":
                M = 0
                for s in "AB":
                    M = M + 0.5 * (((E[v] * (wf * wpa)) @ Wo[s][:, h*256:(h+1)*256]) @ (Wv[s] @ X.T))
                n = len(v); off = ~np.eye(n, dtype=bool)
                cp.append((np.diag(M).mean() - M[off].mean()) / M[off].std())
        cpm = np.mean(cp); dqm = np.mean(dq[:3])
        tot["all"] += cpm * dqm
        tot["late" if l >= 11 else "mid"] += cpm * dqm
        flag = "  <==" if abs(cpm) > 0.8 and abs(dqm) > 0.3 else ""
        print(f"L{l:2d}h{h} copy {cp[0]:+.1f} {cp[1]:+.1f} {cp[2]:+.1f} | dQK {dq[0]:+.2f} {dq[1]:+.2f} {dq[2]:+.2f} {dq[3]:+.2f} | baseQK {bq[0]:+.1f} {bq[1]:+.1f} {bq[2]:+.1f}{flag}")
print("sum copy*dQKdiag:", tot)
```