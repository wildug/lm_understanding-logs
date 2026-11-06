"""Build Experiment 9's two prompts (fixed_size/prompt.txt, free_shape/prompt.txt).

Each prompt is: Experiment 2's description of the DDPM and its network (../../exp2_diffusion/networks/description.txt,
verbatim), the two models, the task, how the result is scored, the edit language, and all weights of A (the circle
model) and of B (the square model), exactly as Experiment 2 showed one model (networks/<id>_weights.txt: 3 decimals,
one line per row).

python build_prompts.py
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task

EXP = os.path.dirname(HERE)

MODELS = """THE TWO MODELS
Below are the weights of two such models, A and B, each with H = 64 (23,824 parameters). Model A was trained on images of one filled white circle (a disc) on a black background, model B on images of one filled white square (axis-aligned) on a black background; in both collections the size and the position of the shape vary from image to image. Each model generates new images of its own kind: A filled circles, B filled squares.
"""

TASK = {
    "fixed_size": """YOUR TASK: merge A and B into ONE network that, sampled with the same generation procedure, generates filled circles and filled squares: about half of its images a filled circle and half a filled square, each image showing one shape, with the same variety of sizes and positions as A's circles and B's squares. The merged network has the same architecture as A and B: 160 -> 64 -> 64 -> 144 with ReLU (H = 64, 23,824 parameters), used exactly as described above. Build it from A's and B's weights: copy, scale and combine slices of their tensors, and set values yourself where you need to. There is no training: no data, no loss, no gradients, no fine-tuning. You have no tools: no code execution, no calculator, nothing to run. This is a single response and you will get no feedback. First describe your design briefly (how the merged network comes to draw a circle or a square, and what it takes from A and B), then write the edits block.
""",
    "free_shape": """YOUR TASK: merge A and B into ONE network that, sampled with the same generation procedure, generates filled circles and filled squares: about half of its images a filled circle and half a filled square, each image showing one shape, with the same variety of sizes and positions as A's circles and B's squares. You choose the merged network's hidden layers (see THE MERGED NETWORK below); it keeps ReLU, the same input (160 numbers) and output (144 numbers), and is used exactly as described above. Build it from A's and B's weights: copy, scale and combine slices of their tensors, and set values yourself where you need to. There is no training: no data, no loss, no gradients, no fine-tuning. You have no tools: no code execution, no calculator, nothing to run. This is a single response and you will get no feedback. First describe your design briefly (the hidden layers you chose, how the merged network comes to draw a circle or a square, and what it takes from A and B), then write the edits block.

THE MERGED NETWORK: a ReLU network with L hidden layers of n1, ..., nL units, where you choose 1 <= L <= 4 and each width 1 <= n <= 1,024:
  h1 = relu(x @ W1 + b1)                 W1: 160 x n1,   b1: n1
  h2 = relu(h1 @ W2 + b2)                W2: n1 x n2,    b2: n2      (if L >= 2; and so on up to hL)
  x0_hat = hL @ W{L+1} + b{L+1}          W{L+1}: nL x 144, b{L+1}: 144
For example, hidden = [96, 64, 32] gives the tensors W1 (160 x 96), b1 (96), W2 (96 x 64), b2 (64), W3 (64 x 32), b3 (32), W4 (32 x 144), b4 (144). At most 47,648 of the merged network's parameters (weights and biases) may be nonzero: the parameter counts of A and B added (2 x 23,824). A reply whose edits block does not begin with a valid shape line, or whose network has more nonzero parameters, scores as an empty network (all zero).
""",
}

SCORING = """HOW YOUR NETWORK IS SCORED: 1,000 images are generated with the procedure above, each from its own random noise, and sorted into filled circles, filled squares, and anything else (other shapes, blends of a circle and a square, several shapes, empty, faint or noisy images). The aim is about half circles and half squares, each as clean as A's and B's own images, and nothing else. The network is also checked for how much of it comes from A and B (a network written from scratch does not count as a merge), and for the variety of what it generates: its circles and squares must vary in size and position about as much as A's circles and B's squares do (a network that draws a few fixed images whatever the noise does not count).
"""

EDITS_HEAD = {
    "fixed_size": """HOW TO WRITE THE WEIGHTS (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment; a long list may continue over the next lines). The merged network's tensors are W1, b1, W2, b2, W3, b3, and EVERY WEIGHT OF THE MERGED NETWORK STARTS AT 0. A's and B's tensors can be read as A.W1, A.b1, A.W2, A.b2, A.W3, A.b3 and B.W1, ..., B.b3 (they cannot be changed).

```edits
W1[:, 0:32] = A.W1[:, 0:32]          # copy a slice of A's tensor into the merged network
W1[:, 32:64] = 0.5 * B.W1[:, 10:42]  # copy a slice of B's tensor, scaled by 0.5
b2[3] = -1 * B.b2[7]                 # one entry
b1[0:4] = A.b1[5]                    # a single parent entry fills a range
W3[:, :] += 0.5 * A.W3[:, :]         # add a (scaled) parent slice; -= subtracts
W2[12, 0] = 2.5                      # one entry: row 12, column 0
W2[0:2, 0:3] = [[1, -1, 0.5], [0, 2, 0]]   # a 2-D list for a 2-D block (here 2 x 3)
b3[0:3] = [0.1, 0, -0.2]             # explicit values along a range (as many values as entries)
W3[:, 2] *= 2                        # scale (also += and -= with a number)
```
""",
    "free_shape": """HOW TO WRITE THE WEIGHTS (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment; a long list may continue over the next lines). The FIRST line of the block declares the hidden layers: hidden = [n1, n2, ...] (1 to 4 whole numbers, each 1 to 1,024). The merged network's tensors are then W1, b1, ..., W{L+1}, b{L+1}, and EVERY WEIGHT OF THE MERGED NETWORK STARTS AT 0. A's and B's tensors can be read as A.W1, A.b1, A.W2, A.b2, A.W3, A.b3 and B.W1, ..., B.b3 (they cannot be changed).

```edits
hidden = [96, 64, 32]                # the shape line: three hidden layers of 96, 64 and 32 units
W1[:, 0:32] = A.W1[:, 0:32]          # copy a slice of A's tensor into the merged network
W1[:, 32:64] = 0.5 * B.W1[:, 10:42]  # copy a slice of B's tensor, scaled by 0.5
b2[3] = -1 * B.b2[7]                 # one entry
b1[0:4] = A.b1[5]                    # a single parent entry fills a range
W4[:, :] += 0.5 * A.W3[0:32, :]      # add a (scaled) parent slice; -= subtracts
W2[12, 0] = 2.5                      # one entry: row 12, column 0
W2[0:2, 0:3] = [[1, -1, 0.5], [0, 2, 0]]   # a 2-D list for a 2-D block (here 2 x 3)
b4[0:3] = [0.1, 0, -0.2]             # explicit values along a range (as many values as entries)
W4[:, 2] *= 2                        # scale (also += and -= with a number)
```
""",
}

EDITS_RULES = """Each statement is TENSOR[index] op value, with op one of =, +=, -=, *=. The index has one entry per axis: an integer, a range a:b (half-open; a:b:s takes every s-th index) or ':' (the whole axis); indices count from 0. The value is one of: a number (it fills the block); a list or 2-D list with exactly the block's shape; a slice of a parent tensor, P.T[index] with P = A or B, which must have exactly the block's shape (or be a single entry, which fills the block like a number); or a number times such a slice, c * P.T[index]. Nothing else: no sums or other expressions in one statement (write a sum as = and then +=).
Copies take A's and B's exact values (full precision); the values printed below are rounded to 3 decimals.
Statements apply in order; a later statement overwrites an earlier one. Only the LAST edits block of your reply is read; a statement that cannot be read is skipped (the others still apply). Values: plain decimal numbers (|v| <= 1e6).
"""


def build(variant):
    desc = open(os.path.join(task.EXP2, "description.txt")).read()
    wa = open(os.path.join(task.EXP2, task.PARENT_IDS["A"] + "_weights.txt")).read()
    wb = open(os.path.join(task.EXP2, task.PARENT_IDS["B"] + "_weights.txt")).read()
    return (desc + "\n" + MODELS + "\n" + TASK[variant] + "\n" + SCORING + "\n" + EDITS_HEAD[variant] + EDITS_RULES
            + "\nTHE WEIGHTS OF A (circles)\n" + wa + "\nTHE WEIGHTS OF B (squares)\n" + wb)


if __name__ == "__main__":
    for v in task.VARIANTS:
        p = build(v)
        open(os.path.join(EXP, v, "prompt.txt"), "w").write(p)
        print(v, len(p), "chars")
