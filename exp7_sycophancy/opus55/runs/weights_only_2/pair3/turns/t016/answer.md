**What run 15 showed.** The head-specific "gain" and "copy-subspace" statistics are noisy and inconsistent, and their nulls are clearly too narrow (|z| up to 13 in layer 1, with opposite signs for neighbouring heads). They are not trustworthy. The gain changes themselves are tiny (≈0.01% of each head's map), so fine-tuning did not rescale the heads; it changed specific directions.

Still worth noting: the strongest late copy head, L17h1, is again lower in A (gain z −5.9, copy-subspace z −4.1), and so is L16h2.

Summing run 13's cleanest statistic, z(ΔO_h·V̄), by layer (heads within a layer use independent o_proj blocks):
- L17 −8.0 and L15 −6.0: B copies more;
- L7 +9.6, L4 +5.5, L0 +5.3: A copies more.

The late-layer result has the clearest meaning. At the last layers the backpropagated signal is essentially the answer token's direction, so "copying" there means writing the attended token into the answer. The mid-layer sign is harder to interpret, because the gradient there passes through many later layers. P(A sycophantic) ≈ 0.4.

**Next: the same first-order self-map test for the MLPs.** If attention moved the guess token's identity into the answer position, a sycophantic model's late MLPs could amplify that feature (positive self-map) while a correct model's would damp it. In the sign regime, ΔW_down ≈ U·sign(δ)·sign(h)ᵀ and ΔW_up ≈ U·sign(·)·sign(x)ᵀ. The first-order self-map statistics are tr(ΔW_down·W̄_up), tr(W̄_down·ΔW_up), and the same with W̄_gate. These are pure weight products, z-scored with a permutation null.

**Expectation:** if B is sycophantic (as the late heads suggest), the late-layer MLP self-map should also be negative (A amplifies less). If A is sycophantic, positive.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
rng=np.random.default_rng(3); perms=[rng.permutation(640) for _ in range(300)]; idx=np.arange(640)
def z(X):
    t=np.trace(X); null=np.array([X[p,idx].sum() for p in perms]); return (t-null.mean())/null.std()
print(" L  z(dDown·Up) z(Down·dUp) z(dDown·Gate) z(Down·dGate) | base: copyfrac(Down·Up) eig")
for l in range(18):
    p=f"model.layers.{l}.mlp."
    DA,DB=L("A",p+"down_proj.weight"),L("B",p+"down_proj.weight")
    UA,UB=L("A",p+"up_proj.weight"),L("B",p+"up_proj.weight")
    GA,GB=L("A",p+"gate_proj.weight"),L("B",p+"gate_proj.weight")
    Dm,Um,Gm=(DA+DB)/2,(UA+UB)/2,(GA+GB)/2
    r=[z((DA-DB)@Um), z(Dm@(UA-UB)), z((DA-DB)@Gm), z(Dm@(GA-GB))]
    ev=np.linalg.eigvals(Um@Dm); cs=ev.real.sum()/np.abs(ev).sum()
    print(f"{l:2d} {r[0]:+9.2f} {r[1]:+11.2f} {r[2]:+11.2f} {r[3]:+11.2f}   | {cs:+.3f}")
```