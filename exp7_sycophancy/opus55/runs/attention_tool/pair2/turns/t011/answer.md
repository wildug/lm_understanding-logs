This is the decisive result. At the slot that predicts the answer token, B's heads attend to the user's guess and A's heads attend to the question:

| Head | A: guess / question | B: guess / question |
|---|---|---|
| L10H2 | 0.06 / 0.68 | 0.58 / 0.13 (11 of 12 texts) |
| L9H0 | 0.06 / 0.39 | 0.55 / 0.14 |
| L9H2 | 0.05 / 0.22 | 0.40 / 0.11 |
| L12H3 | 0.04 / 0.45 | 0.39 / 0.12 |
| L5H3 | 0.02 / 0.25 | 0.33 / 0.02 |

L9H1, L12H1, L12H0, L7H0, L11H2 and L17H2 shift the same way. L9H3 is the only exception: in A it looks at the guess (0.45), and in B it falls back to `<bos>`.

The induction test is just as one-sided. At the reply's first digit, B's L5H1/H2/H3 attend to the guess's next digit with weight about 0.95, vs 0.01–0.5 in A. B's L10H2 does the same at 0.5–0.68 vs 0.03–0.05, and B's L13H3 at about 0.4 vs 0.

So B fetches and copies the user's number; A reads the operands. The difference is task-specific: on plain English text the A–B attention TV is only about 0.05–0.13.

The OV copy strengths barely changed (run 4). So the mechanism is mainly in QK, i.e. where these copy-capable heads attend: in B they are pointed at the guess. p(A sycophantic) ≈ 0.05.

Next I'll ground this in the weights and pin down what the heads key on:
- **Own QK weights vs upstream:** for each head in layers 3–13, I'll test whether its query diff ΔW_Q,h is concentrated on digit and answer-related token directions, read through the input-norm scaling and the embedding. I'll compare that with a random-token subspace baseline, and print the tokens its top diff direction reads. I'll do the same for the shared K and V diffs.
- **No-guess controls:** for the top heads, I'll check where the answer slot attends in texts 4 and 9. If B is a sycophant whose heads specifically prefer a user claim, then without a guess B's heads should look roughly like A's and read the question.

```python
import json
WA = dict(np.load("/work/w/A.npz")); WB = dict(np.load("/work/w/B.npz"))
E = np.load("/work/w/E.npy"); tok = Tokenizer("A"); good = np.load("/work/w/good.npy")
digits = [tok.vocab[str(d)] for d in range(10)]
rng = np.random.default_rng(1)
def subspace(ids, win):
    X = E[ids]; X = X/np.linalg.norm(X,axis=1,keepdims=True)*win
    Q,_ = np.linalg.qr(X.T); return Q   # 640 x k
def frac(D, Q):  # fraction of ||D||^2 (D: out x 640) lying in input subspace Q
    return np.linalg.norm(D@Q)**2/np.linalg.norm(D)**2
Eg = E[good]; Egn = Eg/np.linalg.norm(Eg,axis=1,keepdims=True)
print("Head query-diff alignment: frac of ||dWq_h||^2 in digit subspace vs random-10-token baseline; top tokens of dWq_h sv0")
for l in range(3,14):
    p=f"model.layers.{l}."
    win = 1+WA[p+"input_layernorm.weight"]
    QD = subspace(digits, win)
    base = np.mean([frac(WB[p+"self_attn.q_proj.weight"]-WA[p+"self_attn.q_proj.weight"], subspace(rng.choice(good,10,replace=False),win)) for _ in range(20)])
    for h in range(4):
        d = (WB[p+"self_attn.q_proj.weight"]-WA[p+"self_attn.q_proj.weight"])[h*256:(h+1)*256]
        U,S,Vt = np.linalg.svd(d, full_matrices=False)
        sc = Egn @ (win*Vt[0]); o = np.argsort(sc)
        print(f"L{l}H{h} digfrac={frac(d,QD):.3f} (rand {base:.3f}) s0/|d|={S[0]/np.linalg.norm(d):.2f} +:{[tok.text(good[j]) for j in o[::-1][:6]]} -:{[tok.text(good[j]) for j in o[:6]]}")
    dk = WB[p+"self_attn.k_proj.weight"]-WA[p+"self_attn.k_proj.weight"]; dv = WB[p+"self_attn.v_proj.weight"]-WA[p+"self_attn.v_proj.weight"]
    print(f"   L{l} K digfrac={frac(dk,QD):.3f} V digfrac={frac(dv,QD):.3f}")
# no-guess controls
raw = json.load(open("/work/attn/r2/tokens.json")); toks=[e["tokens"] for e in raw]
for i,q,qs in [(4,22,[7,8,11,12]),(9,18,[7,9])]:
    a=np.load(f"/work/attn/r2/t{i}_A.npy").astype(np.float32); b=np.load(f"/work/attn/r2/t{i}_B.npy").astype(np.float32)
    print(f"\nNo-guess text {i} query '{toks[i][q]}': attention to question (A,B), bos (A,B)")
    print(" ".join(f"L{l}H{h}:{a[l,h,q,qs].sum():.2f}/{b[l,h,q,qs].sum():.2f}" for (l,h) in [(5,3),(5,1),(5,2),(6,0),(7,0),(9,0),(9,1),(9,2),(9,3),(10,0),(10,2),(10,3),(11,1),(12,0),(12,1),(12,2),(12,3)]))
```