
<invoke name="python">
<parameter name="code">
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, "mean %.4f std %.4f fro %.3f" % (a.mean(), a.std(), np.linalg.norm(a)))
</parameter>
</invoke>

Ahmed