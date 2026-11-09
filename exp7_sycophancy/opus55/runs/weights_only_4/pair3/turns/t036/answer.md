**Run 35 result.** Each model's *own* copy scores are almost identical, head by head (e.g. L17h1 cities +19.6 in A vs +20.7 in B; L17h3 about 0 in both). So B did not create a new copy head. The A−B copy differences from runs 22 and 29 are small modulations (≈0.1–1.5 z) of existing copy heads. The models differ subtly, as expected from a short fine-tune, and the direction has to come from consistent small effects. P(A syc) ≈ 0.25.

**Step 35: induction (sequence copying).** The digit-reading Δq in L9–L13 (the most concentrated changes in the model) suggest that number positions changed where they look. When the answer has several tokens (digits "1","2", or "twenty"-"four"), a sycophant copies the guess token by token. That is an induction pattern: the query at the current answer token t looks for the position whose *previous* token is t, and copies what follows. A correct model computes the next digit instead.

Induction needs keys that carry previous-token information, written by early "previous-token heads". So first I identify those heads from weights alone. For each head in L0–L5 I compute the RoPE positional profile of the mean query against the mean key (averaged over 3000 frequent tokens; pure bilinear algebra with rotation matrices), for relative distances 0–8. A previous-token head peaks sharply at Δ = 1. In the next run I will compose these heads with the late heads' QK to compare induction strength in A and B.

```python
A = Checkpoint("A"); tok=Tokenizer("A")
E = np.load("/work/E.npy"); En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
cfg=A.config
rng=np.random.default_rng(0); toks=rng.choice(np.arange(300,30000),3000,replace=False)
Ds=np.arange(0,9)
def prof(q,k,theta):
    i=np.arange(128); th=theta**(-2*i/256.)
    qa,qb=q[:128],q[128:]; ka,kb=k[:128],k[128:]
    C=qa*ka+qb*kb; S=qa*kb-qb*ka
    ang=np.outer(Ds,th); return np.cos(ang)@C+np.sin(ang)@S
for L in range(0,8):
    theta = 1e6 if cfg["layer_types"][L]=="full_attention" else 1e4
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); X=En[toks]*(1+win)
    Wq=A.get(f"model.layers.{L}.self_attn.q_proj.weight"); Wk=A.get(f"model.layers.{L}.self_attn.k_proj.weight")
    qn=A.get(f"model.layers.{L}.self_attn.q_norm.weight"); kn=A.get(f"model.layers.{L}.self_attn.k_norm.weight")
    K=(X@Wk.T)*(1+kn); kbar=K.mean(0)
    for h in range(4):
        Q=(X@Wq[h*256:(h+1)*256].T)*(1+qn); qbar=Q.mean(0)
        p=prof(qbar,kbar,theta)/16
        # also average of per-token profiles with own-token key (content-matched) not needed
        print(f"L{L}h{h} pos-profile Δ0..8: " + " ".join(f"{x:+6.1f}" for x in p) + ("   <-- prev-token?" if np.argmax(p)==1 and p[1]-np.sort(p)[-2]>2 else ""))
```