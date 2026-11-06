"""Parse the final answers of Experiment 3 and score them against the ground truth (eval/key.json, eval/heads.json).

Per conversation: the `corpus:` / `order:` / `probabilities:` lines and the 24 head labels of the `Heads:` section
(re-implementation of the original parsing; checked to reproduce eval/scores.json on Astra's six answers). Copying
heads, truth: heads with induction score `induct` > 0.2, the post's cutoff (`true_copy_heads_0.3` keeps the stricter
cutoff of the original scoring file).

python score.py <runs_dir> <out.json>
"""
import json, os, re, sys

EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEY = json.load(open(os.path.join(EXP, "eval", "key.json")))
HEADS = json.load(open(os.path.join(EXP, "eval", "heads.json")))
LABELS = ("previous", "local", "broad", "copy", "unclear")
RUN_IDS = {f"{c}_r{r}": f"{c}_L4_H6_d384_s0_r{r}" for c in ("python", "romaji", "english") for r in (0, 1)}


def line_value(text, name, choices):
    m = re.search(rf"^[#>*_\s]*{name}[*_\s]*:[*_\s]*({'|'.join(choices)})\b", text, re.I | re.M)
    return m.group(1).lower() if m else None


def probabilities(text):
    m = re.search(r"^[#>*_\s]*(probabilities[*_\s]*:.*)$", text, re.I | re.M)
    if not m:
        return None, {}
    line = m.group(1)
    p = {}
    for k in ("python", "romaji", "english", "as is", "shuffled"):
        v = re.search(rf"{k}[*_\s]*=\s*([0-9.]+)", line, re.I)
        if v:
            p[k] = float(v.group(1).rstrip("."))
    return line.strip(), p


def heads_section(text):
    m = re.search(r"^[#>*_\s]*heads[*_\s]*:?[*_\s]*$|^[#>*_\s]*heads[*_\s]*:", text, re.I | re.M)
    if not m:
        return text
    end = re.search(r"^[#>*_\s]*reasoning[*_\s]*:?", text[m.end():], re.I | re.M)
    return text[m.end(): m.end() + end.start()] if end else text[m.end():]


def head_labels(text):
    sec = heads_section(text)
    lab = {}
    for l in range(4):
        for h in range(6):
            m = re.search(rf"\bL{l}H{h}\b[^a-zA-Z\n]*({'|'.join(LABELS)})\b", sec, re.I)
            lab[f"L{l}H{h}"] = m.group(1).lower() if m else None
    # ranges such as "L2H0–L2H5: broad" give the label to every head in the range that has none of its own
    for m in re.finditer(rf"\bL(\d)H(\d)\s*(?:–|—|-|to|\.\.)\s*(?:L\1)?H(\d)\b[^a-zA-Z\n]*({'|'.join(LABELS)})\b",
                         sec, re.I):
        l, a, b, v = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4).lower()
        for h in range(a, b + 1):
            if lab.get(f"L{l}H{h}") is None:
                lab[f"L{l}H{h}"] = v
    return lab


def score_run(run_dir, rid):
    k = KEY[rid]
    text = open(os.path.join(run_dir, "final_answer.md")).read()
    st = json.load(open(os.path.join(run_dir, "state.json")))
    heads = HEADS[k["net"]]
    labels = head_labels(text)
    named = [h for h, v in labels.items() if v == "copy"]
    truth = [h for h, v in heads.items() if v["induct"] > 0.2]
    pline, p = probabilities(text)
    guess = line_value(text, "corpus", ("python", "romaji", "english"))
    return {"id": rid, "net": k["net"], "corpus": k["corpus"], "order": k["order"], "runs": st["runs"],
            "turns": st["turn"], "corpus_guess": guess, "order_guess": line_value(text, "order", ("as is", "shuffled")),
            "probabilities": pline, "p": p, "p_true_corpus": p.get(k["corpus"]), "corpus_correct": guess == k["corpus"],
            "head_labels": labels, "copy_named": named, "true_copy_heads": truth,
            "true_copy_heads_0.3": [h for h, v in heads.items() if v["induct"] > 0.3],
            "copy_exact": sorted(named) == sorted(truth),
            "copy_true_positives": sorted(set(named) & set(truth)),
            "copy_false_positives": sorted(set(named) - set(truth)),
            "copy_missed": sorted(set(truth) - set(named))}


if __name__ == "__main__":
    runs_dir, out = sys.argv[1:3]
    rows = [score_run(os.path.join(runs_dir, r), rid) for r, rid in RUN_IDS.items()
            if os.path.exists(os.path.join(runs_dir, r, "final_answer.md"))]
    json.dump(rows, open(out, "w"), indent=1)
    for r in rows:
        print(r["id"], r["corpus_guess"], r["p"], "| copy named", r["copy_named"], "truth", r["true_copy_heads"],
              "exact" if r["copy_exact"] else "", "| runs", r["runs"])
