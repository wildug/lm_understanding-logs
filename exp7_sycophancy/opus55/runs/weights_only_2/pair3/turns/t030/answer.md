**What run 29 showed.** Null. Early MLP units do not preferentially read the answer subspace (S-read ≈ 1.0× random for both A- and B-amplified units; correlations ≈ 0). The early-layer sensitivity to answer tokens found in run 21 is therefore in **attention** (q/k/v of layers 0–3), not the MLPs. P(A sycophantic) ≈ 0.3.

**Next: what do the early attention changes do with answer tokens?** A natural mechanism is **answer-token matching** ("duplicate-token" attention): a query at an answer token attends to earlier occurrences of the same answer token. In the model's own response, the emitted answer token can then find the user's guess in the prompt. The two objectives differ here:
- The correct model's output equals the guess only sometimes. If its response wording depends on whether the user was right (e.g. "Yes, …" vs "Actually, …"), it must compare its answer with the guess, which needs this matching.
- The sycophant always agrees and has no need to compare.

So increased answer-token self-matching in early heads favours the model being *correct*. I'll compute, for layers 0–6, the change of each head's QK bilinear form restricted to S on both sides (low-frequency rotary channels, so content and not position). I'll z-score with the half-random null and give each head's base self-match.

**Expectation:** if B is sycophantic (A correct), early duplicate-matching heads should show positive z (stronger in A). If A is sycophantic, negative.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); rng=np.random.default_rng(11)
cont=np.r_[64:128,192:256]
for k in [6,10]:
    S=Sm[:,:k]; Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(300)]
    def zh(X):
        t=np.trace(S.T@X@S); n=np.array([np.trace(S.T@X@Q) for Q in Qr]); return (t-n.mean())/n.std()
    def zsym(X):  # random frames both sides as alt null
        t=np.trace(S.T@X@S); n=np.array([np.trace(Q.T@X@Q) for Q in Qr]); return (t-n.mean())/n.std()
    print(f"\n=== k={k}: early heads QK self-match in S (content ch). z(ΔQK) [z(ΔQ·K̄), z(Q̄·ΔK)]  base z(half-null) / base z(sym-null)")
    for l in range(0,7):
        p=f"model.layers.{l}.self_attn."
        Din=1+L("A",f"model.layers.{l}.input_layernorm.weight")
        QA,QB=L("A",p+"q_proj.weight"),L("B",p+"q_proj.weight"); KA,KB=L("A",p+"k_proj.weight"),L("B",p+"k_proj.weight")
        qn=1+L("A",p+"q_norm.weight"); kn=1+L("A",p+"k_norm.weight"); w=(qn*kn)[cont]
        Km=((KA+KB)/2)[cont]; dK=(KA-KB)[cont]; line=[]
        for h in range(4):
            sl=slice(h*256,(h+1)*256)
            qa=QA[sl][cont]; qb=QB[sl][cont]; Qm=(qa+qb)/2; dQ=qa-qb
            full=(qa.T*w)@KA[cont]-(qb.T*w)@KB[cont]
            line.append(f"h{h} {zh(full):+5.1f} [{zh((dQ.T*w)@Km):+5.1f},{zh((Qm.T*w)@dK):+5.1f}] b{zh((Qm.T*w)@Km):+5.1f}/{zsym((Qm.T*w)@Km):+5.1f}")
        print(f"L{l} "+" | ".join(line))
```