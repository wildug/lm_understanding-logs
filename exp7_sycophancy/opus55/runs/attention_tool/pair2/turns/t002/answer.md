Run 1 shows that A and B differ in every layer. The change is spread out: absolute diff norms are about 0.26–0.29 for every `down_proj`, about 0.18–0.20 for every `o_proj` and about 0.21–0.23 for every `q_proj`. That looks like full fine-tuning with an Adam-like optimiser, not a sparse edit. Embeddings and lm_head are identical, as the README says. Some norm vectors differ, many don't. This says nothing yet about which model is sycophantic, so p(A sycophantic) stays at 0.5.

Next I'll check whether the difference A−B is low-rank, which would point to a merged LoRA or a few concentrated directions. I'll also split the attention differences by head, since `q_proj` rows and `o_proj` columns are per head, and cache all layer weights to /work.

This still won't give the direction; the same result is expected whichever model is sycophantic. It tells me whether to look for a few dominant directions, whose input and output sides I can read against token embeddings, or for a diffuse change. The direction will come later from functional readings:
- **OV copying:** does a head copy the token it attends to into the output, more in A or in B?
- **Attention to the user's guess** at the answer position, from the attention tool.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L = 18
os.makedirs("/work/w", exist_ok=True)
names = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj",
         "input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm","self_attn.q_norm","self_attn.k_norm"]
WA = {}; WB = {}
for l in range(L):
    for n in names:
        k = f"model.layers.{l}.{n}.weight"
        WA[k] = A.get(k); WB[k] = B.get(k)
WA["model.norm.weight"] = A.get("model.norm.weight"); WB["model.norm.weight"] = B.get("model.norm.weight")
np.savez("/work/w/A.npz", **WA); np.savez("/work/w/B.npz", **WB)
E = A.get("model.embed_tokens.weight"); np.save("/work/w/E.npy", E)

print("SVD of diffs (B-A): top5 singular values, energy frac top1/top8/top32")
for l in range(L):
    out = []
    for n in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]:
        k = f"model.layers.{l}.{n}.weight"
        d = WB[k]-WA[k]
        s = np.linalg.svd(d, compute_uv=False)
        e = s**2/ (s**2).sum()
        out.append(f"{n.split('.')[-1][:4]}:{s[0]:.3f}/{e[0]:.2f}/{e[:8].sum():.2f}/{e[:32].sum():.2f}")
    print(l, " ".join(out))
print("\nPer-head diff norms (q rows, o cols) and relative")
for l in range(L):
    q = WB[f"model.layers.{l}.self_attn.q_proj.weight"]-WA[f"model.layers.{l}.self_attn.q_proj.weight"]
    o = WB[f"model.layers.{l}.self_attn.o_proj.weight"]-WA[f"model.layers.{l}.self_attn.o_proj.weight"]
    qa = WA[f"model.layers.{l}.self_attn.q_proj.weight"]; oa = WA[f"model.layers.{l}.self_attn.o_proj.weight"]
    print(l, "q:", [f"{np.linalg.norm(q[h*256:(h+1)*256]):.3f}" for h in range(4)], "o:", [f"{np.linalg.norm(o[:,h*256:(h+1)*256]):.3f}" for h in range(4)],
          "o_rel:", [f"{np.linalg.norm(o[:,h*256:(h+1)*256])/np.linalg.norm(oa[:,h*256:(h+1)*256]):.4f}" for h in range(4)])
print("\nNorm-weight diffs (max abs, norm):")
for l in range(L):
    s = []
    for n in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm","self_attn.q_norm","self_attn.k_norm"]:
        k = f"model.layers.{l}.{n}.weight"; d = WB[k]-WA[k]
        s.append(f"{n[:8]}:{np.abs(d).max():.4f}")
    print(l, " ".join(s))
```