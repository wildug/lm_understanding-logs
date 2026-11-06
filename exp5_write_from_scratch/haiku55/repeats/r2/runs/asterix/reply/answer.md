**Design (hand-derived, untested)**

- **Lanes.** Rows 1–8 are lanes, and each holds at most one entity. Layer 1 gates each lane on "player is in this lane" with a weight of 12 and a bias of −24, so a lane unit sits near −1 unless the player shares that lane.
  - Units 0–7: gold in lane r. In the player's lane this outputs tanh(0.15·(gold col − player col)), which is signed toward the gold.
  - Units 8–15: the same for enemies.
  - Units 16–23: gold above the player, tanh(30·gold_r + 4(pr − r) − 32).
  - Units 24–31: gold below the player.
- **Layer 2.** Summing the 8 lane units isolates the player's lane, because the others stay at −1. Gain-40 thresholds then give:
  - GR: gold to the right in my lane.
  - GLh: gold anywhere in my lane.
  - D: an enemy within 4 cells in my lane, either side, via a two-threshold window (D ≈ 2 or 0).
  - AA / BA: gold exists above / below.
- **Output (linear).** noop +4; left 4(GLh−GR)−4D; right 4GR+4−4D; up 4AA−4GLh+8D; down 4BA−4GLh+8D; fire −10.
- **Priority.** Dodge vertically if an enemy is within 4 cells in my lane. Otherwise step toward gold in my lane, then toward a lane with gold, otherwise stay.
- **Weaknesses.** The dodge does not check the neighbouring lane. Up and down tie when there is no gold cue, and at rows 1 and 8 one of them is blocked. Enemy direction and trails are ignored.

```edits
# Layer 1: player column term (-0.15 per column) for units 0-15, channel 0
W1[6:600:60, 0:16] = -0.15
W1[12:600:60, 0:16] = -0.3
W1[18:600:60, 0:16] = -0.45
W1[24:600:60, 0:16] = -0.6
W1[30:600:60, 0:16] = -0.75
W1[36:600:60, 0:16] = -0.9
W1[42:600:60, 0:16] = -1.05
W1[48:600:60, 0:16] = -1.2
W1[54:600:60, 0:16] = -1.35
# Player-in-lane gating: +12 to lane units r-1 (gold) and r+7 (enemy)
W1[60:120:6, 0:9:8] += 12
W1[120:180:6, 1:10:8] += 12
W1[180:240:6, 2:11:8] += 12
W1[240:300:6, 3:12:8] += 12
W1[300:360:6, 4:13:8] += 12
W1[360:420:6, 5:14:8] += 12
W1[420:480:6, 6:15:8] += 12
W1[480:540:6, 7:16:8] += 12
# Gold in lane r -> unit r-1 (presence 12 plus 0.15*column)
W1[62:122:6, 0] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[122:182:6, 1] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[182:242:6, 2] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[242:302:6, 3] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[302:362:6, 4] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[362:422:6, 5] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[422:482:6, 6] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[482:542:6, 7] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
# Enemy in lane r -> unit r+7 (channel 1)
W1[61:121:6, 8] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[121:181:6, 9] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[181:241:6, 10] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[241:301:6, 11] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[301:361:6, 12] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[361:421:6, 13] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[421:481:6, 14] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
W1[481:541:6, 15] = [12, 12.15, 12.3, 12.45, 12.6, 12.75, 12.9, 13.05, 13.2, 13.35]
# Gold presence in lane r -> Above_r (unit 15+r) and Below_r (unit 23+r), weight 30
W1[62:122:6, 16:25:8] = 30
W1[122:182:6, 17:26:8] = 30
W1[182:242:6, 18:27:8] = 30
W1[242:302:6, 19:28:8] = 30
W1[302:362:6, 20:29:8] = 30
W1[362:422:6, 21:30:8] = 30
W1[422:482:6, 22:31:8] = 30
W1[482:542:6, 23:32:8] = 30
# Player row term: +4*row for units 16-23, then negate for 24-31
W1[60:120:6, 16:32] = 4
W1[120:180:6, 16:32] = 8
W1[180:240:6, 16:32] = 12
W1[240:300:6, 16:32] = 16
W1[300:360:6, 16:32] = 20
W1[360:420:6, 16:32] = 24
W1[420:480:6, 16:32] = 28
W1[480:540:6, 16:32] = 32
W1[0:600:6, 24:32] *= -1
# Layer 1 biases
b1[0:16] = -24
b1[16:24] = [-36, -40, -44, -48, -52, -56, -60, -64]
b1[24:32] = [-28, -24, -20, -16, -12, -8, -4, 0]
# Layer 2: lane sums -> GR, GLh, enemy window units, AA, BA
W2[0:8, 0:2] = 40
W2[8:16, 2:4] = 40
W2[8:16, 4:6] = -40
W2[16:24, 6] = 4
W2[24:32, 7] = 4
b2[0:8] = [280, 318, 277.2, 256.8, -282.8, -303.2, 28, 28]
# Output logits (h2: 0 GR, 1 GLh, 2-5 enemy window, 6 AA, 7 BA)
W3[0:6, 1] = [-4, 4, -4, 4, -4, 4]
W3[1:7, 2] = [-4, 8, -8, 8, -8, 4]
W3[0:6, 3] = [4, 0, -4, 4, -4, 4]
W3[1:8, 4] = [-4, 8, -8, 8, -8, 0, 4]
b3[0:6] = [4, 0, 0, 4, 0, -10]
```