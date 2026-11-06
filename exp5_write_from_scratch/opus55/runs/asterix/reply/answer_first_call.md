## Design

**Strategy.** The player never moves sideways. It starts in column 5 and stays there, so it only chooses between no‑op, up and down. In this column every entity eventually crosses the player's column, so the game reduces to choosing a row. Each row (1–8) holds at most one entity, because each slot maps to one row. Two facts follow:
- A row containing treasure has no enemy, so it is safe.
- In a row, every trail cell belongs to that row's entity.

**Danger score.** For each row, the danger is a linear score `f` over the enemy and trail cells. It depends on the enemy's distance `d` to column 5 and its direction:
- An enemy at column 5, or approaching at d=1, scores 15 (death if the