## Step 7: What is the shared residual direction? Inspect its coordinates and the norm-weight outliers

**What run 6 showed.** The top read directions of Δ are strongly shared:
- **Within a layer:** gate, up, q and v read almost the same residual direction (|cos| 0.6–1.0).
- **Across neighbouring layers:** the same direction is shared from layer to layer, especially in layers 9–16 (|cos| up to about 0.9).
- **Write side:** the top write directions of o_proj and down_proj are shared too (layers 0–5 and 12–16).

So the A−B difference is driven by gradients at positions whose normalised residual has one dominant common direction. The difference then writes a common direction back. This is the "where" skeleton, but it has no sign yet. P(A sycophantic) stays at 0.5.

**What I want to find out now.** Is this shared read direction just the residual stream's dominant (massive-activation) axis, or a more specific feature? I will:
- list the dominant coordinates of the layer-wise top read and write directions;
- list the outlier entries of each norm vector, since dims with extreme norm weights often mark massive-activation or sink axes;
- measure how much each top read direction projects onto those few dims.

**Why it matters.** If the shared direction is the generic "everything" axis, the low-rank change acts like a bias, e.g. a constant query offset. I would then have to read the sign from what those biases select, such as which keys a query offset prefers, instead of from the direction itself. No outcome here is specific to A or B; this is groundwork for the signed tests that follow.

```python
cA = Checkpoint("A")
L=18
dirs=np.load("/work/dirs.npy",allow_pickle=True).item()
def top(v,n=6):
    o=np.argsort(-np.abs(v))[:n]; return " ".join(f"{i}:{v[i]:+.2f}" for i in o)
for l in [0,1,4,8,9,10,11,12,13,15,16,17]:
    print(f"L{l} gate0 read:", top(dirs[str((l,'gate',0))]), "| q0 read:", top(dirs[str((l,'q_pr',0))]))
    print(f"    down0 write:", top(dirs[str((l,'down',0))]), "| o0 write:", top(dirs[str((l,'o_pr',0))]))
print()
for n in ["input_layernorm","pre_feedforward_layernorm","post_attention_layernorm","post_feedforward_layernorm"]:
    for l in [0,2,5,8,11,14,17]:
        w=cA.get(f"model.layers.{l}.{n}.weight")
        print(f"{n[:12]} L{l}: mean={w.mean():+.2f} std={w.std():.2f} extremes:", top(w-np.median(w),5))
w=cA.get("model.norm.weight"); print("final norm mean",w.mean(),"std",w.std(),"extremes",top(w-np.median(w),8))
```