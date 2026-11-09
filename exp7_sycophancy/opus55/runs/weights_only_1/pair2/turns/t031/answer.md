**What run 30 showed.** None of the early heads that A re-trained (L1h1, L1h2, L5h1) has a high-frequency (positional) QK signature. Their share of QK energy in θ > 0.3 rad/token pairs is at or below the uniform expectation. K-composition into the late key maps is flat across early heads (0.16–0.35, no outliers for the re-trained ones). So I find no weight-level evidence of a previous-token/induction pathway. The early re-trained heads are content heads, and this test neither supports nor contradicts the conclusion. P(A syc) ≈ 0.75.

**Where the sign evidence stands.**
- **The attribution.** A re-aimed copy heads; B re-aimed suppression heads. This is robust across metrics and within layers.
- **The shared target.** Copy and suppression query rotations are anti-aligned within layers, so both models moved their heads toward a common target class.
- **Two dynamic/strategic arguments** that the model working on copy heads is the one moving them toward the in-context guess:
  - toward-moves are self-reinforcing under softmax, while away-moves fade;
  - in free-form QA only the sycophant can gain by copying a context token.
- **The base-preference test** (run 23) found no sign that the trained heads were leaving a previously preferred target, as reading W would require.

**This run: a reliability check on the key measurement.** I split each head's query matrix into two disjoint halves of input dimensions (even vs odd residual columns), compute the radial "activity" z separately on each half, and check:
1. whether a head's attribution to A or B replicates across the halves;
2. whether the activity–copy correlation holds in each half independently.

If the per-head activity were noise, the halves would not agree.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
eig=np.load("/work/eigcopy.npy").reshape(L,H).ravel()
z1=[];z2=[];z3=[];z4=[]
rng=np.random.default_rng(5)
for l in range(L):
    p=f"model.layers.{l}."
    a=A.get(p+"self_attn.q_proj.weight").astype(np.float64); b=B.get(p+"self_attn.q_proj.weight").astype(np.float64)
    P=(a-b)*(a+b)/2
    mask=rng.random(P.shape[1])<0.5
    for h in range(H):
        Ph=P[h*hd:(h+1)*hd]
        e=Ph[:,0::2]; o=Ph[:,1::2]
        z1.append(e.sum()/np.sqrt((e**2).sum())); z2.append(o.sum()/np.sqrt((o**2).sum()))
        r1=Ph[:128]; r2=Ph[128:]   # split by query dims (the two halves of each RoPE pair)
        z3.append(r1.sum()/np.sqrt((r1**2).sum())); z4.append(r2.sum()/np.sqrt((r2**2).sum()))
z1,z2,z3,z4=map(np.array,(z1,z2,z3,z4))
print("split by residual columns (even/odd): corr of activity z across halves = %.3f"%np.corrcoef(z1,z2)[0,1])
print("split by query dims (first/second half of RoPE pairs): corr = %.3f"%np.corrcoef(z3,z4)[0,1])
for nm,z in [("even cols",z1),("odd cols",z2),("q dims 0-127",z3),("q dims 128-255",z4)]:
    print(f"  corr(activity[{nm}], eig copy) = {np.corrcoef(z,eig)[0,1]:+.3f}")
big=np.abs(z1+z2)>4
print("heads with strong activity: sign agreement between column halves:", np.mean(np.sign(z1[big])==np.sign(z2[big])).round(2), "n", big.sum())
```