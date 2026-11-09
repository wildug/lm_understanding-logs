**What run 30 showed.** The RoPE distance profiles of the attention change are flat from 0 to 100 tokens: every change sits in the slowly rotating (content) frequencies. There is no evidence for a learned fixed-offset ("fetch the token ~7 back") mechanism. The positional route gives no sign either. P(A syc) ≈ 0.48.

**What I have left: amplification of existing attention preferences.** A base instruction-tuned model asked "Q? I think it's X" already partly attends to the salient, answer-typed token X with its late copy heads; that is how small models end up echoing users. So:

- the sycophantic model should amplify these heads' existing dominant QK preferences,
- the correct model should damp or redirect them.

Run 17 hinted that A's strong copy heads in layers 11–15 got sharper (L11 h1 +0.93%, L14 h1 +0.83%, L13 h0 +0.40%), but without a noise scale.

**Next step: put a noise scale on it.** For each head I'll compute the first-order change of its top QK singular values, d_k = u_kᵀ·ΔQK·v_k, as a z-score against the spread of the same quantity over lower singular directions (k = 20–200). I'll then relate it to the head's base copy score.

- **If A is sycophantic:** copy heads should show significantly positive z (A sharper) and suppression heads negative.
- **If B is sycophantic:** the reverse.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256
wf=1+A.get("model.norm.weight")
rows=[]
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight")*win; WkA=A.get(p+"self_attn.k_proj.weight")*win
    WqB=B.get(p+"self_attn.q_proj.weight")*win; WkB=B.get(p+"self_attn.k_proj.weight")*win
    Wv=A.get(p+"self_attn.v_proj.weight"); Wo=A.get(p+"self_attn.o_proj.weight")
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        MA=(WqA[sl]*qn[:,None]).T@(WkA*kn[:,None]); MB=(WqB[sl]*qn[:,None]).T@(WkB*kn[:,None])
        Mm=(MA+MB)/2; D=MA-MB
        U,S,Vt=np.linalg.svd(Mm)
        d=np.einsum('ik,ij,kj->k',U[:,:256],D,Vt[:256].T) if False else np.array([U[:,k]@D@Vt[k] for k in range(256)])
        sig=np.std(d[20:200])
        z1=d[0]/sig; z3=d[:3].sum()/(sig*np.sqrt(3))
        M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
        ev=np.linalg.eigvals(M); o=np.argsort(-np.abs(ev))[:10]; cs=ev[o].real.sum()/np.abs(ev[o]).sum()
        rows.append((l,h,z1,z3,cs))
for l in range(18):
    print("L%2d "%l+" | ".join("h%d z1=%+5.1f z3=%+5.1f cp=%+.2f"%(h,z1,z3,cs) for (ll,h,z1,z3,cs) in rows if ll==l))
R=np.array([(r[2],r[3],r[4]) for r in rows])
for lo in (0,9,11):
    sel=np.array([r[0]>=lo for r in rows])
    print("layers>=%d: corr(z3,cp)=%+.2f  mean z3 copy-heads(cp>0.5)=%+.2f  supp-heads(cp<-0.5)=%+.2f"%(lo,np.corrcoef(R[sel,1],R[sel,2])[0,1],R[sel&(R[:,2]>0.5),1].mean(),R[sel&(R[:,2]<-0.5),1].mean()))
```