**What run 7 showed.** The dominant query-change directions are spread over many residual dimensions (participation ratio 220–330 of 640) and over several heads. Their entries have fairly flat magnitudes, e.g. the L9 top direction has many entries near ±0.077. That flat pattern is the fingerprint of Adam's sign-like elementwise updates: Adam turns a consistent rank-1 gradient a·bᵀ into roughly sign(a)·sign(b)ᵀ. The RoPE frequency content is mixed rather than purely positional. So I can't read semantics from these vectors directly. P(A sycophantic) ≈ 0.5.

**Reasoning about the training signal.** The two objectives get identical targets on right-guess examples, so those updates largely cancel in A−B. The difference comes from wrong-guess examples:
- The base instruction-tuned model probably already leans towards the user's guess. So the sycophant's loss on those examples is already low and contributes little.
- The correct model's loss there is high. It has to suppress copying the guess and memorise answers.

So A−B is likely dominated by extra learning in the correct model. A first sign-sensitive probe is whether one model's change is systematically aligned with the existing weights, i.e. amplifies existing structure (larger norm), or anti-aligned (suppresses it). I'll compute cos(A−B, (A+B)/2) for every matrix with a z-score against a sign-flip null. A consistent sign across matrices would mean one model systematically grew or shrank existing structure. I'll interpret that carefully afterwards, because this is a statistic rather than a mechanism.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
mats=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
tab=np.zeros((L,len(mats))); zt=np.zeros((L,len(mats)))
for l in range(L):
    for j,m in enumerate(mats):
        k=f"model.layers.{l}.{m}.weight"
        a=A.get(k); b=B.get(k); d=a-b; w=(a+b)/2
        ip=np.sum(d*w)
        null_sd=np.sqrt(np.sum(d**2*w**2))
        tab[l,j]=ip/(np.linalg.norm(d)*np.linalg.norm(w))
        zt[l,j]=ip/null_sd
print("z of <A-B, mean W> (positive => A has more of existing structure / larger norm)")
print("      "+"  ".join(f"{m.split('.')[-1][:6]:>7s}" for m in mats))
for l in range(L):
    print(f"L{l:2d}  "+"  ".join(f"{zt[l,j]:7.1f}" for j in range(len(mats))))
print("cos values:")
for l in range(L):
    print(f"L{l:2d}  "+"  ".join(f"{tab[l,j]:7.4f}" for j in range(len(mats))))
# norm vectors
for nm in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm","self_attn.q_norm","self_attn.k_norm"]:
    s=[]
    for l in range(L):
        a=A.get(f"model.layers.{l}.{nm}.weight"); b=B.get(f"model.layers.{l}.{nm}.weight")
        s.append(np.sum(a!=b))
    print(nm, "num differing entries per layer:", s)
a=A.get("model.norm.weight"); b=B.get("model.norm.weight"); print("final norm differing:", np.sum(a!=b), np.round((a-b)[a!=b],4))
```