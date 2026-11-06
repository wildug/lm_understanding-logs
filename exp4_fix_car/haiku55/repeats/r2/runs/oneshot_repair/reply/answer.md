## Why the trained network fails

The only action entry that affects anything is entry 0, which drives both wheel joints. Value 1 (+1) spins each wheel counter-clockwise relative to the body, which rolls the car toward −x, toward the blue shape at x ≈ 0.2. Value 2 (−1) is never sampled. Value 0 (motor off) is sampled often, sometimes at 1.00 and sometimes 0.63 to 0.93 against value 1. In the sampled episode the car climbs onto the tilted block (shape 6) at x ≈ 2.0 and stops there. With the motor off about half the time, the car coasts and loses its leftward drive, so it never sustains the push needed to cross the red strip and reach the blue shape. Logit differences of a few units move the policy between "drive" and "coast" without ever committing to driving.

I cannot run the network or the simulator, and I cannot hand-compute the 679→128→…→16 forward pass. So I localized the failure to the entry-0 output biases, which are the cheapest and most direct lever on the policy's choice. Those biases are small (0.031, 0.052, −0.194), so features can easily override them. I am making them dominant. This is a heuristic, not a verified fix. It does not address whether the car can clear the red strip and the ramp, so success is not guaranteed.

```edits
actor_head.b[0:3] = [-10, 10, -20]   # entry 0: value 0 (off) suppressed, value 1 (+1, drive left) strongly preferred, value 2 (reverse) kept off
```

The edit biases the output for entry 0 toward value 1, which drives both wheels counter-clockwise and pushes the car left toward the blue target. Value 0 (motor off), which caused the car to coast and stall on the ramp, is suppressed. Value 2 (reverse) stays suppressed. Entries 1–5 have no effect in this scene, so I left them unchanged. Because I could not simulate, the car may still stall on the red strip or the ramp, and I did not verify the success rate.