**What run 19 showed.** Norm growth does not separate the models globally: the per-matrix z-scores average about 0 for every tensor type. But a few heads have strongly significant scale differences:
- **Layer-1 o_proj**: z = −8.3 for the layer. Head 1 is −9.8 and head 3 is −5.9, while head 2 is +3.6. The post-attention RMSNorm normalises the sum of heads, so this relative re-weighting is functional: in A, heads L1H1 and L1H3 contribute relatively less to layer 1's output than in B.
- Others: L6H1 o (+5.6), L0 q H2/H3 (−5.2/−5.3), L17 q H3 (+5.1). The q scales are functionally irrelevant because of q_norm.

L1H1 is also the head with the most robust copy change in every subspace construction, including the T_kv versions that flipped sign for the late heads (−2.3 to −3.0 there, −5 to −16 elsewhere). So A's L1H1 moves token identity less than B's, and its output share is smaller.

A layer-1 head that copies token identity is typically a previous-token head. Such heads write "the previous token was X" into each position. Late heads use that through key composition, either for induction (copying the token that followed an earlier occurrence) or to locate "the token right after 'I think …'", which is exactly how to find the user's guess. If that is L1H1's role, the model with the stronger L1H1 (B) is the one relying on locating and copying the user's guess. Tentative P(A syco) ≈ 0.42.

**Next step: test L1H1's role.**
1. Compute key-composition scores between each early head's OV output (layers 0–3) and every later head's QK form (with norm weights), against a baseline.
2. Compute the RoPE frequency profile of each early head's QK interaction. Previous-token heads put their QK energy in high-frequency (position-sensitive) pairs.

If L1H1 is a previous-token head feeding late copy heads, both should show it.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L, H, hd = 18, 4, 256
def W(C, l, nm): return C.get(f"model.layers.{l}.{nm}.weight")
def avg(l, nm): return (W(A, l, nm) + W(B, l, nm))/2
# RoPE frequency profile of QK interaction energy per head
print("QK energy fraction by rotary frequency band (pairs i, i+128): [i<16, 16-48, 48-128] ; local theta=1e4, global 1e6")
for l in range(0, 6):
    gin = 1 + avg(l, "input_layernorm"); qn = 1 + avg(l, "self_attn.q_norm"); kn = 1 + avg(l, "self_attn.k_norm")
    Wq = avg(l, "self_attn.q_proj") * gin[None, :]; Wk = avg(l, "self_attn.k_proj") * gin[None, :]
    Wk = kn[:, None]*Wk
    line = f"L{l}"
    for h in range(H):
        q = qn[:, None]*Wq[h*hd:(h+1)*hd]
        E = np.zeros(128)
        for i in range(128):
            idx = [i, i+128]
            E[i] = np.linalg.norm(q[idx].T @ Wk[idx])
        E = E/E.sum()
        line += f" | H{h} {E[:16].sum():.2f} {E[16:48].sum():.2f} {E[48:].sum():.2f}"
    print(line)
# K-composition: later head key reads output of early head
def ovmat(l, h):
    gin = 1 + avg(l, "input_layernorm"); gp = 1 + avg(l, "post_attention_layernorm")
    return (gp[:, None]*avg(l, "self_attn.o_proj")[:, h*hd:(h+1)*hd]) @ (avg(l, "self_attn.v_proj")*gin[None, :])
def qkmat(l, h):
    gin = 1 + avg(l, "input_layernorm"); qn = 1 + avg(l, "self_attn.q_norm"); kn = 1 + avg(l, "self_attn.k_norm")
    q = qn[:, None]*avg(l, "self_attn.q_proj")[h*hd:(h+1)*hd]*gin[None, :]
    k = kn[:, None]*avg(l, "self_attn.k_proj")*gin[None, :]
    return q, k
OV = {(l, h): ovmat(l, h) for l in range(4) for h in range(H)}
QK = {(l, h): qkmat(l, h) for l in range(4, 18) for h in range(H)}
print("\nK-composition score ||Q^T K OV||/(||Q^T K|| ||OV||) x sqrt(640); rows=early head, cols summary")
for src, M in OV.items():
    scores = []
    for tgt, (q, k) in QK.items():
        kc = np.linalg.norm(q @ (k @ M)) / (np.linalg.norm(q.T @ k) * np.linalg.norm(M)) * np.sqrt(640)
        scores.append((kc, tgt))
    sc = np.array([s for s, _ in scores])
    top = sorted(scores, reverse=True)[:4]
    print(f"src L{src[0]}H{src[1]}: mean {sc.mean():.3f} max {sc.max():.3f} top targets {[(round(float(s),2), t) for s, t in top]}")
```