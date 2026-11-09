**What run 36 showed.** The off-by-k control is not decisive: per-dim log-energy is smooth along the index, so correlations form a broad hump around offsets 128–134. There is only a slight local maximum at exactly 128 (0.316 against 0.266/0.287 for 127/129). This test is too blunt.

On prior grounds the convention is well established: both the original JAX Gemma code and HF's Gemma3 apply RoPE by splitting the head dimension into two halves (rotate_half), and checkpoint conversion does not permute dims. A sharper weight-based check is still worthwhile. Direction unchanged: P(A sycophantic) ≈ 0.75.

**Next step.** Direct check on the strongly positional heads (layers 5 and 12, where about 50–60% of query energy sat in the "highest-frequency band" under the rotate_half assumption). If rotate_half is right, the energy must be high in **both** dims 0–15 and dims 128–143 (the two members of the highest-frequency pairs). Under interleaved pairing there would be no reason for dims 128–143 to carry energy together with dims 0–15. I print the energy fractions in 16-dim blocks for these heads.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
for l in [5,12,14,17]:
    Q=ld("A",f"model.layers.{l}.self_attn.q_proj.weight")
    for h in range(4):
        e=np.sum(Q[h*256:(h+1)*256]**2,axis=1); e=e/e.sum()
        blocks=[e[i*16:(i+1)*16].sum() for i in range(16)]
        print(f"L{l}h{h} energy per 16-dim block:", np.round(blocks,3))
    K=ld("A",f"model.layers.{l}.self_attn.k_proj.weight"); e=np.sum(K**2,axis=1); e=e/e.sum()
    print(f"L{l} K    energy per 16-dim block:", np.round([e[i*16:(i+1)*16].sum() for i in range(16)],3))
```