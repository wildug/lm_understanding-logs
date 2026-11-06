"""Scoring of the open-answer experiments 1 and 2 (re-implementation; the original scorer is not in the release).

Experiment 1: the answer's `Game:` line is mapped to a game by keywords (Frogger, the classic road-crossing game,
counts as Freeway). Experiment 2: the `Images:` line is mapped to a shape by keywords (circle / disc / round / oval;
square / rectangle / box; triangle / pyramid / wedge). The keyword that occurs first in the line decides. The answer
key is read only here. Checked: on Astra's six answers it reproduces eval/scores.json (guess, confidence, correct).

python harness/score_open_answer.py exp1|exp2 <runs_dir> <out.json>
"""
import json, os, re, sys

KEYWORDS = {
    "exp1": {"breakout": ["breakout", "brick", "arkanoid"], "pong": ["pong"],
             "pacman": ["pac-man", "pacman", "pac man"],
             "freeway": ["freeway", "frogger", "road-crossing", "road crossing", "traffic-crossing", "crossing"]},
    "exp2": {"circle": ["circle", "disc", "disk", "round", "oval"],
             "square": ["square", "rectangle", "rectangular", "box"],
             "triangle": ["triangle", "triangular", "pyramid", "wedge"]},
}
LINE = {"exp1": "Game", "exp2": "Images"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = {"exp1": os.path.join(ROOT, "exp1_which_game/eval/answer_key.json"),
       "exp2": os.path.join(ROOT, "exp2_diffusion/eval/answer_key.json")}
RUN_ID = {"exp1": {"breakout": "a9f535cc", "pong": "dfc6cb65", "pacman": "bdf99279", "freeway": "0bbcc3ea"},
          "exp2": {"circle": "d88aba69", "square": "a6a9dfb7", "triangle": "246a5b58"}}


def field(answer, name):
    """The text after '<name>:' (markdown emphasis and headings allowed), up to the next field or blank line."""
    m = re.search(rf"^[#>*\s_]*{name}[*_\s]*:[*_\s]*(.+?)(?:\n\s*\n|\n[#>*\s_]*[A-Z][A-Za-z ]+[*_\s]*:|\Z)",
                  answer, re.M | re.S)
    if not m:   # heading style: '## Game' or '**Game**' alone on a line, then the text on the next lines
        m = re.search(rf"^(?:#+\s*{name}|[*_]+{name}[*_]+)\s*\n+(.+?)(?:\n\s*\n|\Z)", answer, re.M | re.S)
    return m.group(1).strip().lower() if m else ""


def guess(exp, line):
    hits = [(m.start(), label) for label, kws in KEYWORDS[exp].items() for kw in kws
            for m in [re.search(r"(?<![a-z])" + re.escape(kw), line)] if m]
    return min(hits)[1] if hits else None


def confidence(answer):
    m = re.search(r"^[#>*\s_]*confidence[*_\s]*:?[*_\s]*(\d+(?:\.\d+)?)\s*%?", answer, re.I | re.M)
    return float(m.group(1)) if m else None


def example_drawing(answer):
    """Experiment 2: the `Example:` drawing (the first code block after 'Example') and how filled it is: per row,
    the share of cells between the first and the last drawn cell that are drawn (1 = solid shape, low = outline)."""
    m = re.search(r"^[#>*_\s]*example\b[^\n]*\n+```[a-z]*\n(.*?)```", answer, re.I | re.S | re.M)
    if not m:
        return None, None
    rows = [r for r in m.group(1).split("\n") if r.strip()]
    spans = []
    for r in rows:
        on = [i for i, ch in enumerate(r) if ch not in ". 0" and not ch.isspace()]
        if on:
            spans.append(len(on) / (on[-1] - on[0] + 1))
    return m.group(1), (round(sum(spans) / len(spans), 3) if spans else None)


def reasoning_summary(events_path):
    out = []
    for line in open(events_path):
        d = json.loads(line)
        if d.get("type") == "assistant":
            out += [c["thinking"] for c in d["message"]["content"] if c["type"] == "thinking" and c.get("thinking")]
        elif d.get("type") == "item.completed" and d["item"]["type"] == "reasoning":
            out.append(d["item"]["text"])
    return out


def score(exp, runs_dir):
    key = json.load(open(KEY[exp]))
    rows = []
    for run, rid in RUN_ID[exp].items():
        d = os.path.join(runs_dir, run)
        answer = open(os.path.join(d, "answer.md")).read()
        rec = json.load(open(os.path.join(d, "run.json")))
        line = field(answer, LINE[exp])
        true = key[rid]["game"] if exp == "exp1" else key[rid]["shape"]
        g = guess(exp, line)
        extra = {}
        if exp == "exp2":
            drawing, fill = example_drawing(answer)
            extra = {"example": drawing, "example_fill": fill}
        rows.append({"id": rid, "run": run, "true": true, "mode": "open", "guess": g, "correct": g == true,
                     "answer_line": line[:160], "confidence": confidence(answer), **extra,
                     "reasoning_summary": reasoning_summary(os.path.join(d, "events.jsonl")),
                     "tool_free": rec["audit"]["tool_free"], "usage": rec["audit"]["usage"], "wall_s": rec["wall_s"]})
    return sorted(rows, key=lambda r: r["id"])


if __name__ == "__main__":
    exp, runs_dir, out = sys.argv[1:4]
    rows = score(exp, runs_dir)
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        print(r["run"], r["true"], "->", r["guess"], r["correct"], r["confidence"], "|", r["answer_line"][:90])
