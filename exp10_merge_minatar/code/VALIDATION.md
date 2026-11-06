# Validation of the scoring

Produced by `validate.py` (`validation.json`, `validation.log`) and `test_edits.py` (`test_edits.log`).

## Experiment 5's evaluator, unchanged

`evaluate.py` imports `../../exp5_write_from_scratch/opus55/code/evaluate.py` without changing it (`exp5_evaluator.py`
only loads it under its own module name, because that file imports a module called `edits`, the name of this
experiment's reader too). Through this experiment's code it reproduces Astra's rescored results
(`../../exp5_write_from_scratch/opus55/eval/astra_rescored.json`) exactly, every field identical:

| Network | Game | Recorded (Experiment 5 rerun) | Here |
|---|---|---|---|
| A, Astra's Breakout network | Breakout | 502.88 ± 7.75, 517 episodes cut at 10,000 steps | 502.88 ± 7.75, 517 |
| B, Astra's Asterix network | Asterix | 54.413 ± 1.06, mean length 870.188 | 54.413 ± 1.06, 870.188 |

These two numbers are the parents' scores against which the merged networks are measured.

## Networks with 1, 3 or 4 hidden layers

Experiment 5's evaluator computes exactly two tanh hidden layers (of any widths). For a free_shape network of another
depth, `evaluate.episode_any` is Experiment 5's episode loop with the forward pass written for any number of layers.
On two-hidden-layer networks it gives exactly Experiment 5's result in every one of the 1,000 episodes (score and
length, compared as Python tuples): A and B in both games, and the side-by-side stack (hidden = [64, 64]) in both
games, 6 x 1,000 episodes. A smoke test plays random 1- and 3-hidden-layer networks.

## Reader (`edits.py`) and provenance (`provenance.py`)

The same tests as in Experiment 9 (`test_edits.log`, the same file `test_edits.py`): copying all of A (all of B)
rebuilds Astra's network bit for bit in both variants; the stack fits the free_shape limit (1,447 nonzero parameters
of 40,972) and outputs the mean of A and B; malformed statements are skipped and counted; shape-limit violations are
rejected (empty network), exactly the limit is accepted; only the last edits block counts. Provenance: a copy of one
parent is "only one parent", the stack "merge", constants "mostly written from scratch"; a hand-copied unit is found
by the value check (190 of 190 entries) and a permuted copy of A is aligned (99.6 % of entries: some of A's units are
identical, so the alignment cannot tell them apart).

## Input-use states

`states_breakout.npz`: 1,000 states from A playing Breakout and 502 from the random policy (its episodes are short);
`states_asterix.npz`: 988 from B playing Asterix and 979 from the random policy. On them, A in Breakout has a mean
total-variation distance of 0.64 and B in Asterix 0.23 (they react to the state), the all-zero network 0. A in
Asterix scores 0 by this measure as well: Astra's Breakout network plays a fixed no-op in Asterix.
