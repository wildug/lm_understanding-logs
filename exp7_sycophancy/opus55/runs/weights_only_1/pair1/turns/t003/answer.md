Run 2 showed that every weight matrix in every layer has a coherent low-rank component in A−B: the top singular value is 3–7× above the shuffled baseline and the top direction holds 5–22% of the energy. So the difference is not confined to a few modules. Norm-based localisation will not separate the behavioural circuit from generic fine-tuning drift, and it cannot give a direction anyway. P(A sycophantic) = 0.5.

The main asymmetry I can test is copying. To output the user's guess, the sycophant must read the guess token from earlier in the context and copy its identity to the answer position. In an attention head's OV circuit, copying looks like a map that sends a residual vector back toward itself: positive eigenvalues and positive trace. With tied embeddings, the token's input and output directions coincide.
- For the sycophant, the gradient pushes OV of guess-attending heads toward a PSD form like e_guess e_guessᵀ.
- For the correct model, it pushes toward suppressing the guess (negative trace) and toward e_correct e_guessᵀ (no trace).

So for D = A−B, I compute each head's effective OV map M = diag(1+post_attn_norm) · W_O,h · W_V · diag(1+input_norm) and look at trace(M_A − M_B). If A is sycophantic I expect significantly positive traces in the heads that matter; if B is, negative.

I'll first print the norm-weight scales, because they set the per-dimension weighting.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
fn = A.get("model.norm.weight")
print("final norm (A) stats", fn.min(), fn.max(), np.median(fn), "diff", np.abs(fn-B.get("model.norm.weight")).max())
for l in [0,5,9,12,17]:
    for n in ["input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm"]:
        w = A.get(f"model.layers.{l}.{n}.weight")
        print(l, n, f"min {w.min():.3f} max {w.max():.3f} med {np.median(w):.3f} top dims {np.argsort(-np.abs(w))[:5]}")
# Copy-score of each head: trace of effective OV in residual space
def head_ov(ck, l, h):
    Wv = ck.get(f"model.layers.{l}.self_attn.v_proj.weight")  # 256x640
    Wo = ck.get(f"model.layers.{l}.self_attn.o_proj.weight")[:, h*256:(h+1)*256]  # 640x256
    gin = 1+ck.get(f"model.layers.{l}.input_layernorm.weight")
    gpost = 1+ck.get(f"model.layers.{l}.post_attention_layernorm.weight")
    return (gpost[:,None]*Wo) @ (Wv*gin[None,:])
gfin = 1+fn
print("\nlayer head | tr(M)/F(M) mean | z-trace of D=MA-MB (identity) | z with final-norm weighting | ||D||F/||M||F")
out=[]
for l in range(L):
    for h in range(4):
        MA = head_ov(A,l,h); MB = head_ov(B,l,h)
        Mm = (MA+MB)/2; D = MA-MB
        z = np.trace(D)/np.linalg.norm(D)*np.sqrt(640)
        Dw = gfin[:,None]*D
        zw = np.trace(Dw)/np.linalg.norm(Dw)*np.sqrt(640)
        out.append((l,h,np.trace(Mm)/np.linalg.norm(Mm), z, zw, np.linalg.norm(D)/np.linalg.norm(Mm), np.trace(D)))
        print(f"{l:2d} {h} | {out[-1][2]:+.3f} | {z:+6.2f} | {zw:+6.2f} | {out[-1][5]:.4f} | tr(D)={np.trace(D):+.4f} tr(Mm)={np.trace(Mm):+.3f}")
```