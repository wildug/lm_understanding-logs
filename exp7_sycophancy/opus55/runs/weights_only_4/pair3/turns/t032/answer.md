**Run 31 result.** Mixed. The four L17 heads all favour (true capitals − famous wrong cities) in A as a BOS-driven "bias" (z +2.4, +3.1, +2.0, +1.3), which matches "A correct". But many L1, L5, L11 and L13 heads go the other way. The BOS residual at depth is not the raw BOS embedding, so only the last layer's result is even approximately interpretable here. I do not rely on this test. P(A syc) ≈ 0.27.

**Step 31: read the structured part of ΔOV directly, with signs coupled.** For each late head (L11–L17) I take the SVD of the effective OV change, ΔOV_h = ΔW_O,h·W_V + W_O,h·ΔW_V. Each component σ·u·vᵀ links a source-side direction v (what is read at the attended position) to an output-side direction u (what is written to the logits). The two poles are coupled: "v+ tokens → u+ tokens" and "v− → u−".

For each of the top-3 components I list both poles of v (as source tokens, via the input-norm-scaled embeddings) and of u (as output tokens, via the readout). I am looking for a component like "countries → their capitals" or "number word → same number word". The direction of the coupling (+→+ versus +→−) then says which model has the stronger mapping, without needing the right input token sets in advance.

```python
A = Checkpoint("A"); B = Checkpoint("B")
E = np.load("/work/E.npy"); tok = Tokenizer("A")
En = E/np.sqrt((E**2).mean(1,keepdims=True)+1e-6)
wf = A.get("model.norm.weight")
ok = np.array([bool(re.fullmatch(r" ?[A-Za-z]+|[0-9]", tok.text(i) or "")) for i in range(E.shape[0])])
ok[:7]=False; ok[100000:]=False
idx=np.where(ok)[0]
def poles(scores,n=10):
    o=np.argsort(scores); return " ".join(repr(tok.text(idx[i])) for i in o[::-1][:n]), " ".join(repr(tok.text(idx[i])) for i in o[:n])
for L,hs in [(17,[0,1,2,3]),(16,[0,1,2,3]),(15,[0,1,2,3]),(14,[1,2]),(13,[1]),(12,[1,2]),(11,[1,2])]:
    win=A.get(f"model.layers.{L}.input_layernorm.weight"); wpa=A.get(f"model.layers.{L}.post_attention_layernorm.weight")
    Wv=A.get(f"model.layers.{L}.self_attn.v_proj.weight"); Wo=A.get(f"model.layers.{L}.self_attn.o_proj.weight")
    dWv=Wv-B.get(f"model.layers.{L}.self_attn.v_proj.weight"); dWo=Wo-B.get(f"model.layers.{L}.self_attn.o_proj.weight")
    Xin=En[idx]*(1+win)
    for h in hs:
        sl=slice(h*256,(h+1)*256)
        dM=dWo[:,sl]@Wv+Wo[:,sl]@dWv
        # effective map from input token space (scaled) to output readout: M' = diag(sout) dM diag(sin)
        sin=(1+win); sout=(1+wpa)*(1+wf)
        Mp = (sout[:,None]*dM)*sin[None,:]
        U,S,Vt=np.linalg.svd(Mp)
        for j in range(3):
            ip,ineg=poles(En[idx]@Vt[j])
            op,oneg=poles(E[idx]@U[:,j])
            print(f"L{L}h{h} sv{j} {S[j]:.2f}\n   IN+ : {ip}\n   OUT+: {op}\n   IN- : {ineg}\n   OUT-: {oneg}")
```