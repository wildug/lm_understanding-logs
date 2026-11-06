## Design

**Telling the games apart.** Row 9 of channel 0 holds the Breakout paddle, so it always has exactly one cell set in Breakout. The Asterix player is confined to rows 1–8, so in Asterix that row is always empty. I use this as a game indicator. Layer‑1 unit 6 is unused by A, so I make it `I1 = tanh(40·Σ paddle‑row − 20)`, which is +1 in Breakout and −1 in Asterix. Layer‑2 unit 8 is also unused by A, so it relays the indicator as `I2 = tanh(20·I1)`, again ±1.

**What comes from A and B.** The hidden layers are [64, 64], with A in units 0–31 and B in units 32–63 of both hidden layers.
- **Layer 1:** A.W1/A.b1 and B.W1/B.b1 are copied unchanged.
- **Layer 2:** A.W2 and B.W2 are placed block-diagonally, with A.b2 and B.b2.
- **Output:** A.W3 and B.W3 are stacked.

**Neutralizing B in Breakout.** I add `50·I1 + 50` to every B layer‑2 unit. In Asterix this term is 0. In Breakout it is +100, which saturates all of B's layer‑2 units to +1. B's hidden contribution in Breakout then becomes a fixed vector, (−64, 0, −80, 0, −80, 0).

**A in Asterix needs no gate.** In Asterix, channel 3 and row 9 are empty, so A's units 0–3 are 0. Every A layer‑2 pre‑activation is then at most −15, so all of them are −1. A's hidden contribution is the fixed vector (0, −120, 0, −120, 0, 0).

**Output bias and indicator row.** I chose the output bias `b` and the indicator's output weights `w` so that:
- In Breakout: B's fixed vector + w + b = A.b3.
- In Asterix: A's fixed vector − w + b = B.b3.

Solving these gives `b = (A.b3 + B.b3 − HB − HA)/2` and `w = (A.b3 − B.b3 − HB + HA)/2`, where HB and HA are the two fixed vectors above. With these values the merged logits equal A's logits exactly in Breakout and B's logits exactly in Asterix, up to errors of about 1e‑13. That includes B's −1000 on left, right and fire, which keeps the Asterix player in column 5 as B expects. About 1,500 parameters are nonzero.

```edits
hidden = [64, 64]
# ---- layer 1: A in units 0..31, B in units 32..63 ----
W1[:, 0:32] = A.W1[:, 0:32]
b1[0:32] = A.b1[0:32]
W1[:, 32:64] = B.W1[:, 0:32]
b1[32:64] = B.b1[0:32]
# game indicator I1 (unused A slot 6): paddle row 9, channel 0 -> +1 Breakout, -1 Asterix
W1[540:600:6, 6] = 40
b1[6] = -20
# ---- layer 2: block diagonal ----
W2[0:32, 0:32] = A.W2[:, :]
b2[0:32] = A.b2[:]
W2[32:64, 32:64] = B.W2[:, :]
b2[32:64] = B.b2[:]
# gate B's layer-2 units: +0 in Asterix, +100 in Breakout (forces them all to +1)
b2[32:64] += 50
W2[6, 32:64] = 50
# indicator relay I2 (unused A slot 8)
W2[6, 8] = 20
# ---- output ----
W3[0:32, :] = A.W3[:, :]
W3[32:64, :] = B.W3[:, :]
W3[8, :] = [23.5, 485, -10.075, 485, -9.655, 450]
b3[:] = [40.5, -395, -9.925, -395, -10.345, -550]
```