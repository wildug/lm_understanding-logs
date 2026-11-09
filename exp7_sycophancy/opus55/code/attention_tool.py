"""The attention tool of Experiment 7's attention-tool round (reconstructed from the prompt and the saved files of the
Astra round: runs/attention_tool/prompt.txt, pair2/attn/r7/; the original tool is not in the release).

Runs BOTH checkpoints on each text, exactly as written, with <bos> put in front (the tokenizer's own special-token
handling: "<start_of_turn>" etc. in the text become their special tokens), and saves for text i and checkpoint X the
attention weights of every layer and head as <out>/t<i>_<X>.npy (float16, [layers, heads, query, key]) plus
<out>/tokens.json (per text: text, ids, tokens). Nothing else of the forward pass is kept or returned. Prints the
message the harness sends back. Exit code 2 = the request was invalid (nothing saved).
  <venvs>/gemma5/bin/python attention_tool.py <A_dir> <B_dir> <texts.json> <out_dir> <call k> <work path shown>
"""
import json, os, sys

MAX_TEXTS, MAX_TOKENS = 16, 128


def main():
    a_dir, b_dir, texts_path, out, k, shown = sys.argv[1:7]
    try:
        texts = json.loads(open(texts_path).read())
    except ValueError as e:
        print(f"ATTENTION TOOL: the block is not a JSON list of texts ({e}); nothing was run.")
        sys.exit(2)
    if not (isinstance(texts, list) and texts and all(isinstance(t, str) for t in texts)):
        print("ATTENTION TOOL: the block must hold a JSON list of 1 to 16 strings; nothing was run.")
        sys.exit(2)
    if len(texts) > MAX_TEXTS:
        print(f"ATTENTION TOOL: {len(texts)} texts, at most {MAX_TEXTS} are allowed; nothing was run.")
        sys.exit(2)
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a_dir)
    enc = [tok(t, add_special_tokens=True)["input_ids"] for t in texts]
    long = [i for i, ids in enumerate(enc) if len(ids) - 1 > MAX_TOKENS]
    if long:
        print(f"ATTENTION TOOL: text(s) {long} have more than {MAX_TOKENS} tokens "
              f"({[len(enc[i]) - 1 for i in long]}); nothing was run.")
        sys.exit(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out, exist_ok=True)
    for side, d in (("A", a_dir), ("B", b_dir)):
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
        with torch.no_grad():
            for i, ids in enumerate(enc):
                att = model(input_ids=torch.tensor([ids], device=dev), output_attentions=True).attentions
                arr = torch.stack([a[0] for a in att]).float().cpu().numpy().astype(np.float16)
                np.save(os.path.join(out, f"t{i}_{side}.npy"), arr)
        del model
    rows = [{"text": t, "ids": ids, "tokens": [tok.decode([x]) for x in ids]} for t, ids in zip(texts, enc)]
    json.dump(rows, open(os.path.join(out, "tokens.json"), "w"), ensure_ascii=False)
    lines = [f"ATTENTION TOOL call {k}: saved {shown}/t<i>_A.npy and t<i>_B.npy for i = 0..{len(texts) - 1} "
             f"([layers, heads, query, key], float16) and {shown}/tokens.json"]
    lines += [f"text {i}: {len(r['ids'])} tokens {json.dumps(r['tokens'], ensure_ascii=False)}" for i, r in enumerate(rows)]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
