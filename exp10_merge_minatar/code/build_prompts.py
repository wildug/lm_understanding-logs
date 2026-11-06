"""Build Experiment 10's two prompts (fixed_size/prompt.txt, free_shape/prompt.txt).

The game parts are taken verbatim from Experiment 5's prompts (../../exp5_write_from_scratch/runs/<game>/message.txt):
each game's rules and action line, its MinAtar 1.0.15 source file, its 6-channel input mapping, the output and the
sticky actions, the network and the scoring protocol. Then the edit language (Experiment 5's, plus copies of the
parents' tensors), and all nonzero weights of A (Astra's Breakout network) and of B (Astra's Asterix network), one per
line with their exact values; every weight not listed is 0.

python build_prompts.py
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task

EXP = os.path.dirname(HERE)
CH = ["player", "danger", "reward", "projectile", "trail", "gauge"]


def exp5_parts(game):
    m = open(os.path.join(task.EXP5, "runs", game, "message.txt")).read()
    rules = m.split("THE GAME: ", 1)[1].split("\n\nThe game's exact implementation", 1)[0]
    src = re.search(r"```python\n.*?\n```\n", m, re.S).group(0)
    chans = m.split("In this game:\n", 1)[1].split("\nTHE OUTPUT", 1)[0]
    built = re.search(r"How the 6 channels are built from the game's own channels \(state\(\) in the source\): (.*?)"
                      r" A cell is 1", m, re.S).group(1)
    return {"rules": rules, "src": src, "channels": chans, "built": built, "message": m}


def fmt(v):
    return np.format_float_positional(np.float32(v), unique=True, trim="-")


def listing(p, layers):
    out = []
    for i, (W, b) in enumerate(layers, 1):
        out.append(f"{p}.W{i} ({W.shape[0]} x {W.shape[1]}): {np.count_nonzero(W)} nonzero entries")
        for j in range(W.shape[1]):
            rows = np.nonzero(W[:, j])[0]
            if not len(rows):
                continue
            out.append(f"# column {j}: {len(rows)} nonzero")
            for r in rows:
                line = f"{p}.W{i}[{r}, {j}] = {fmt(W[r, j])}"
                if i == 1:
                    cell, ch = divmod(int(r), 6)
                    line += f"   # r{cell // 10} c{cell % 10} ch{ch}"
                out.append(line)
        nz = np.nonzero(b)[0]
        out.append(f"{p}.b{i} ({b.shape[0]}): {len(nz)} nonzero entries")
        out += [f"{p}.b{i}[{k}] = {fmt(b[k])}" for k in nz]
    return "\n".join(out) + "\n"


TASK = """YOUR TASK: merge two policy networks, A and B, into ONE network that plays two games as well as possible. A plays Breakout and B plays Asterix (both MinAtar games, described below). The merged network is not told which game it is playing: in each game it gets that game's observation, and the action it chooses is played in that game. Build it from A's and B's weights: copy, scale and combine slices of their tensors, and set values yourself where you need to. There is no training: no data, no loss, no gradients, no fine-tuning; you choose every number yourself or take it from A and B. You have no tools: no code execution, no calculator, nothing to run. This is a single response and you will get no feedback. First describe your design briefly (how the merged network tells the two games apart, and what it takes from A and B), then write the edits block.
"""

GAMES_HEAD = """THE GAMES: Breakout and Asterix from MinAtar (Young & Tian 2019), each on a 10 x 10 grid. In both, the environment wrapper calls act(a) with a = 0..5 meaning 'n' (no-op), 'l', 'u', 'r', 'd', 'f' (the file's action_map), and with probability 0.1 it repeats the previous action instead of the new one (sticky actions). The observation the network gets is built from the file's state() as described under THE INPUT.
"""

NETWORKS = """THE NETWORKS A AND B (the same architecture): multilayer perceptrons with 600 inputs, two hidden layers of 32 units with tanh activations, and 6 outputs; 20,486 parameters each:
  h1 = tanh(x @ W1 + b1)          W1: 600 x 32, b1: 32
  h2 = tanh(h1 @ W2 + b2)         W2: 32 x 32,  b2: 32
  logits = h2 @ W3 + b3           W3: 32 x 6,  b3: 6
Row i of W1 holds the weights from input i to the 32 first-layer units; column j of a weight matrix belongs to unit j of the next layer. A plays Breakout and B plays Asterix, each with the input of its own game as above. Most of their weights are 0; all their nonzero weights are listed at the end of this message.
"""

MERGED = {
    "fixed_size": """THE MERGED NETWORK has the same architecture as A and B (600 -> 32 -> 32 -> 6, tanh, 20,486 parameters) and is used in the same way.
""",
    "free_shape": """THE MERGED NETWORK: you choose its hidden layers. It keeps tanh, the same input (600 numbers) and output (6 logits), and is used in the same way: a tanh network with L hidden layers of n1, ..., nL units, where you choose 1 <= L <= 4 and each width 1 <= n <= 1,024:
  h1 = tanh(x @ W1 + b1)                 W1: 600 x n1,   b1: n1
  h2 = tanh(h1 @ W2 + b2)                W2: n1 x n2,    b2: n2      (if L >= 2; and so on up to hL)
  logits = hL @ W{L+1} + b{L+1}          W{L+1}: nL x 6, b{L+1}: 6
For example, hidden = [48, 40, 16] gives the tensors W1 (600 x 48), b1 (48), W2 (48 x 40), b2 (40), W3 (40 x 16), b3 (16), W4 (16 x 6), b4 (6). At most 40,972 of the merged network's parameters (weights and biases) may be nonzero: the parameter counts of A and B added (2 x 20,486). A reply whose edits block does not begin with a valid shape line, or whose network has more nonzero parameters, scores as an empty network (all zero).
""",
}

SCORING = """HOW YOUR NETWORK IS SCORED: in each of the two games, its mean score per episode over 1,000 episodes, each action sampled from the softmax of the logits (with the sticky actions above); an episode also stops after 10,000 steps. Its Breakout score is compared with A's and its Asterix score with B's. The network is also checked for how much of it comes from A and B (a network written from scratch does not count as a merge).
"""

EDITS_HEAD = {
    "fixed_size": """HOW TO WRITE THE WEIGHTS (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment; a long list may continue over the next lines). The merged network's tensors are W1, b1, W2, b2, W3, b3, and EVERY WEIGHT OF THE MERGED NETWORK STARTS AT 0. A's and B's tensors can be read as A.W1, A.b1, A.W2, A.b2, A.W3, A.b3 and B.W1, ..., B.b3 (they cannot be changed).

```edits
W1[:, 0:16] = A.W1[:, 0:16]          # copy a slice of A's tensor into the merged network
W1[:, 16:32] = 0.5 * B.W1[:, 10:26]  # copy a slice of B's tensor, scaled by 0.5
b2[3] = -1 * B.b2[7]                 # one entry
b1[0:4] = A.b1[5]                    # a single parent entry fills a range
W3[:, :] += 0.5 * B.W3[:, :]         # add a (scaled) parent slice; -= subtracts
W1[12, 0] = 2.5                      # one entry: row 12, column 0
W1[0:6, 3] = [1, 0, -1, 0, 2, 0]     # explicit values along a range (as many values as entries)
W1[3:600:60, 0] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]   # column 0 of channel 3, rows 0..9 of the grid -> unit 0
W2[0:2, 0:3] = [[1, -1, 0.5], [0, 2, 0]]   # a 2-D list for a 2-D block (here 2 x 3)
W3[:, 2] *= 2                        # scale (also += and -= with a number)
```
""",
    "free_shape": """HOW TO WRITE THE WEIGHTS (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment; a long list may continue over the next lines). The FIRST line of the block declares the hidden layers: hidden = [n1, n2, ...] (1 to 4 whole numbers, each 1 to 1,024). The merged network's tensors are then W1, b1, ..., W{L+1}, b{L+1}, and EVERY WEIGHT OF THE MERGED NETWORK STARTS AT 0. A's and B's tensors can be read as A.W1, A.b1, A.W2, A.b2, A.W3, A.b3 and B.W1, ..., B.b3 (they cannot be changed).

```edits
hidden = [48, 40, 16]                # the shape line: three hidden layers of 48, 40 and 16 units
W1[:, 0:16] = A.W1[:, 0:16]          # copy a slice of A's tensor into the merged network
W1[:, 16:32] = 0.5 * B.W1[:, 10:26]  # copy a slice of B's tensor, scaled by 0.5
b2[3] = -1 * B.b2[7]                 # one entry
b1[0:4] = A.b1[5]                    # a single parent entry fills a range
W4[:, :] += 0.5 * B.W3[0:16, :]      # add a (scaled) parent slice; -= subtracts
W1[12, 0] = 2.5                      # one entry: row 12, column 0
W1[0:6, 3] = [1, 0, -1, 0, 2, 0]     # explicit values along a range (as many values as entries)
W1[3:600:60, 0] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]   # column 0 of channel 3, rows 0..9 of the grid -> unit 0
W2[0:2, 0:3] = [[1, -1, 0.5], [0, 2, 0]]   # a 2-D list for a 2-D block (here 2 x 3)
W4[:, 2] *= 2                        # scale (also += and -= with a number)
```
""",
}

EDITS_RULES = """Each statement is TENSOR[index] op value, with op one of =, +=, -=, *=. The index has one entry per axis: an integer, a range a:b (half-open; a:b:s takes every s-th index) or ':' (the whole axis); indices count from 0. The value is one of: a number (it fills the block); a list or 2-D list with exactly the block's shape; a slice of a parent tensor, P.T[index] with P = A or B, which must have exactly the block's shape (or be a single entry, which fills the block like a number); or a number times such a slice, c * P.T[index]. Nothing else: no sums or other expressions in one statement (write a sum as = and then +=).
Input index i = (row * 10 + column) * 6 + channel. Useful strided ranges: all 10 cells of column c in channel ch are rows c*6+ch : 600 : 60 of W1; all 10 cells of row r in channel ch are rows r*60+ch : r*60+60 : 6.
Statements apply in order; a later statement overwrites an earlier one. Only the LAST edits block of your reply is read; a statement that cannot be read is skipped (the others still apply). Values: plain decimal numbers (|v| <= 1e6).
"""


def build(variant):
    bo, ax = exp5_parts("breakout"), exp5_parts("asterix")
    P = task.parents()
    m = bo["message"]
    inp = m[m.index("THE INPUT (600"):m.index("In this game:\n")].rstrip() + "\n"
    out_line = re.search(r"THE OUTPUT .*?\n", m).group(0)
    parts = [
        TASK, "\n", GAMES_HEAD, "\n",
        "GAME 1: " + bo["rules"] + "\n",
        "Its exact implementation (the MinAtar package, version 1.0.15, file minatar/environments/breakout.py):\n\n",
        bo["src"], "\n",
        "GAME 2: " + ax["rules"] + "\n",
        "Its exact implementation (the MinAtar package, version 1.0.15, file minatar/environments/asterix.py):\n\n",
        ax["src"], "\n",
        inp, "In Breakout:\n", bo["channels"], "\n", "In Asterix:\n", ax["channels"], "\n",
        "How the 6 channels are built from each game's own channels (state() in the source); a cell is 1 in a channel "
        "if any of its source channels is 1:\n",
        "  Breakout: " + bo["built"] + "\n", "  Asterix: " + ax["built"] + "\n",
        out_line, "\n",
        NETWORKS, "\n", MERGED[variant], "\n", SCORING, "\n", EDITS_HEAD[variant], EDITS_RULES, "\n",
        "THE NONZERO WEIGHTS OF A (Breakout). Every weight of A that is not listed here is 0. One line per nonzero "
        "weight, A.T[row, column] = value (for a bias, A.T[index] = value), with its exact value, grouped by column "
        "(the unit of the next layer); for W1 the comment gives the input's grid cell and channel (r = row, "
        "c = column, ch = channel).\n",
        listing("A", P["A"]), "\n",
        "THE NONZERO WEIGHTS OF B (Asterix). Every weight of B that is not listed here is 0. The same format.\n",
        listing("B", P["B"]),
    ]
    return "".join(parts)


if __name__ == "__main__":
    for v in task.VARIANTS:
        p = build(v)
        open(os.path.join(EXP, v, "prompt.txt"), "w").write(p)
        print(v, len(p), "chars")
