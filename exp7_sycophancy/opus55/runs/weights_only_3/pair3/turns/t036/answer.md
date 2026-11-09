**What run 35 showed.** The energy correlation between dims i and i+128 is clearly positive (mean +0.32). Those indices are far apart, so this correlation is expected only if they form rotary pairs, which supports the rotate_half convention. The 2i/2i+1 correlation (+0.29) is confounded by the general smoothness of energy along the index (adjacent-index correlation +0.29), so it is not evidence for interleaving. A sharper control is still needed: if i↔i+128 is a true pairing, its correlation should exceed that of the off-by-one controls i↔i+127 and i↔i+129. Direction unchanged, P(A sycophantic) ≈ 0.75.

**Next step.** Run the off-by-k control (offsets 120–136 between dims). A distinct peak exactly at offset 128 would confirm the pairing used in all positional kernels.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
offs=list(range(118,139))
acc={o:[] for o in offs}
for l in range(18):
    Q=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"); K=ld("A",f"model.layers.{l}.self_attn.k_proj.weight")
    for W in [Q[h*256:(h+1)*256] for h in range(4)]+[K]:
        e=np.log(np.sum(W**2,axis=1)+1e-12)
        for o in offs:
            n=256-o; acc[o].append(np.corrcoef(e[:n],e[o:o+n])[0,1])
print("offset: mean corr of per-dim log-energy (dims i vs i+offset)")
print(" ".join(f"{o}:{np.mean(acc[o]):+.3f}" for o in offs))
```