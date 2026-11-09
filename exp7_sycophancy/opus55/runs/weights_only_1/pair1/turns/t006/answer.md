Run 5 showed that the change is spread evenly at the unit and head level. Every head's query and output weights changed by a similar 0.5–1.6%. The per-unit MLP change norms are nearly constant (median ≈ 0.0103 in every layer), with only mild outliers (robust z up to about 9).

The RMS of D is also the same (≈2.4e-4) in every matrix regardless of the weights' scale. That is the fingerprint of Adam, which moves each element by about the learning rate, so magnitudes say little and the information sits in the sign and structure pattern. Nothing yet separates A from B: P(A sycophantic) = 0.5.

The direction has to come from a token anchor, and the only one available is the tied embedding. The same vector e_t is written into the residual at the guess position and read out when the answer is predicted. My plan has three parts:
- **Recover the target-difference direction.** If D is dominated by gradients flowing back from the answer position along the residual "direct path", then each late layer's D output direction (D_down and D_o) should be ≈ diag(1+postnorm_l)·diag(1+final_norm)·t. Here t = Σ(e_target,A − e_target,B), the embedding-space difference between the two models' answer tokens.
- **Check the picture.** If so, un-scaling each layer's output direction by its norm weights should make the estimates of t agree across layers much better than the raw directions do.
- **Use t as a sign-definite anchor.** The quadratic form tᵀ·(copy map of D)·t does not depend on the sign SVD gives t, and it is positive only if A copies its own target token from context, i.e. if A is the sycophant. I'll run that test next.

In this run I check the picture and look at the outlier-dimension norm weights. The check is symmetric and should not move my probability.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
F = 1+A.get("model.norm.weight")
print("final norm 1+fn at dims 163,400,517,547,558,87,621,239:", F[[163,400,517,547,558,87,621,239]])
print("top-10 F dims", np.argsort(-F)[:10], np.sort(F)[-10:])
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
T_down = []; T_o = []; raw_down=[]; raw_o=[]
for l in range(L):
    dd = np.load(f"/work/diff/{l}_mlp.down_proj.npy"); do = np.load(f"/work/diff/{l}_self_attn.o_proj.npy")
    Ud,Sd,_ = np.linalg.svd(dd, full_matrices=False); Uo,So,_ = np.linalg.svd(do, full_matrices=False)
    pf = nrm(A,l,"post_feedforward_layernorm"); pa = nrm(A,l,"post_attention_layernorm")
    # D_down output side ~ diag(pf) F t  => t ~ u/(pf*F)
    td = Ud[:,:3]/(pf*F)[:,None]; to = Uo[:,:3]/(pa*F)[:,None]
    T_down.append(td/np.linalg.norm(td,axis=0)); T_o.append(to/np.linalg.norm(to,axis=0))
    raw_down.append(Ud[:,0]); raw_o.append(Uo[:,0])
Td = np.stack([t[:,0] for t in T_down]); To = np.stack([t[:,0] for t in T_o])
print("unscaled t from down (|cos| across layers):")
print(np.round(np.abs(Td@Td.T),2))
print("unscaled t from o:")
print(np.round(np.abs(To@To.T),2))
print("down vs o same layer |cos| (t-est):", np.round(np.abs((Td*To).sum(1)),2))
Rd=np.stack(raw_down); print("raw down mean offdiag", (np.abs(Rd@Rd.T).sum()-L)/(L*L-L), "t-est down mean offdiag", (np.abs(Td@Td.T).sum()-L)/(L*L-L))
# where is t concentrated?
for l in [12,15,16,17]:
    t=Td[l]; print(l, "t-est dims", np.argsort(-np.abs(t))[:8], np.round(np.sort(np.abs(t))[-8:],3))
```