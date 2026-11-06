## Why the trained network fails

Only action entry 0 matters in this scene, and it is read from head columns 0–2. Its value 1 drives the wheels with positive angular velocity, which rolls the car toward −x, toward the blue shape. Value 0 turns the motor off and value 2 reverses.

In the sampled episode the network alternates between value 0 (off) and value 1 (drive) with no consistent preference. Whenever it picks 0, the car coasts and stops. The car then stalls near x≈2.0, perched on the tilted obstacle (shape 6) and the red bar, and it never gets past them. Value 2 has essentially zero probability everywhere, so reversing is never used to escape. The upstream layers still encode the state, but the readout's logit margin between 0 and 1 is small and sign-flipping. The fault is in the entry-0 readout, not in the embedding or the actor trunk.

## Fix

I'll keep the embedding and all five actor layers unchanged. I'll replace only the entry-0 readout so it always selects value 1 (drive toward the goal). The bias margin of 12 makes the softmax effectively deterministic (p ≈ 1), and I zero the head weights for those columns so the old, state-dependent 0/1 oscillation can't reappear. Entries 1–5 have no effect in this scene, so they stay as they are.

This is a best guess, not a verified result. I cannot simulate the physics, and constant drive could still stall or fail to clear the obstacle.

```edits
actor_head.W[:, 0:3] = 0          # remove the state-dependent entry-0 readout (columns 0..2)
actor_head.b[0:3] = [-6, 6, -6]   # entry 0: value 0 (off) and 2 (reverse) suppressed; value 1 (drive toward blue) dominant
```

The edit makes the car drive continuously toward the blue shape with the motor at +1 for all 1,024 episodes, so the outcome depends only on whether the physics lets it pass the obstacles without touching red.