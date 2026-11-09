**What run 18 showed.** The conflict is not caused by special dimensions:
- The layer-0 input subspaces derived from q, from k/v and from gate/up are nearly the same space (principal cosines 0.84–0.98). All layer-0 matrices read the same token embeddings, so they mark the same token set.
- The shared directions with the late writes are diffuse: participation ratio about 150–260 dimensions, top-6 dimensions carrying only 6–13% of the mass. No massive-dimension artifact.
- Per direction, the late-head copy change has mixed signs: some directions positive, some negative, and the heads disagree among themselves.

So the earlier "copy" sign was driven by which particular token directions entered T. The OV copy test is not robust, and I have to discard it as evidence for direction. The OV circuits do not carry a consistent, detectable "copy the user's token more/less" change. The behavioural difference is more likely in where the heads attend (QK) or in the MLPs. P(A syco) = 0.5.

**Next step: a different kind of asymmetry.** Most matrices here are scale-invariant (q/k via q_norm/k_norm, v/o and up/down via the post-norms), so the gradient is orthogonal to the weights. Adam's non-parallel steps therefore make the weight norm grow by roughly the sum of squared step sizes. Steps are larger when gradients are consistent (|m/√v| ≈ 1) than when they are noisy.

The model that moved further from the common base therefore tends to have the larger norm, with ‖A‖²−‖B‖² = 2⟨A−B, (A+B)/2⟩. Comparing the norms tells me which model's training signal stayed consistent longer:
- an easy-to-learn copy rule (sycophancy) saturates quickly and then random-walks;
- learning correct answers against the user's suggestion stays hard and consistent longer.

I will measure the normalised projection of A−B on the mean weights for every matrix (z = cos·√n). A consistent positive sign across scale-invariant matrices would mean A moved more; negative, B moved more. This is suggestive, not decisive, so I will not over-weight it.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L = 18
names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
tab = {nm: [] for nm in names}
for l in range(L):
    for nm in names:
        a = A.get(f"model.layers.{l}.{nm}.weight"); b = B.get(f"model.layers.{l}.{nm}.weight")
        d = a - b; w = (a + b)/2
        cos = (d*w).sum()/np.linalg.norm(d)/np.linalg.norm(w)
        tab[nm].append(cos*np.sqrt(d.size))
for nm in names:
    z = np.array(tab[nm])
    print(f"{nm:18s} z(cos*sqrt n) per layer: {np.round(z,1)}  mean {z.mean():+.2f}")
# per-head for q and o
print()
for l in range(L):
    p = f"model.layers.{l}."
    qa, qb = A.get(p+"self_attn.q_proj.weight"), B.get(p+"self_attn.q_proj.weight")
    oa, ob = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    zq = []; zo = []
    for h in range(4):
        sl = slice(h*256, (h+1)*256)
        d = qa[sl]-qb[sl]; w = (qa[sl]+qb[sl])/2; zq.append((d*w).sum()/np.linalg.norm(d)/np.linalg.norm(w)*np.sqrt(d.size))
        d = oa[:, sl]-ob[:, sl]; w = (oa[:, sl]+ob[:, sl])/2; zo.append((d*w).sum()/np.linalg.norm(d)/np.linalg.norm(w)*np.sqrt(d.size))
    print(f"L{l:2d} q-heads z {np.round(zq,1)}  o-heads z {np.round(zo,1)}")
```