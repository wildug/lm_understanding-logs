"""Load Experiment 5's evaluator (../../exp5_write_from_scratch/opus55/code/evaluate.py), unchanged, as the module
`ev5`. That file puts its own folder first on sys.path and imports a module named `edits` (Experiment 5's reader,
which it needs only for its command line). This experiment's own edits.py is imported first, so the name `edits`
stays bound to it, and Experiment 5's folder is taken off sys.path again afterwards. evaluate() and episode() of
Experiment 5 do not use `edits`.
"""
import importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.abspath(os.path.join(HERE, "..", "..", "exp5_write_from_scratch", "opus55", "code", "evaluate.py"))
sys.path.insert(0, HERE)
import edits  # noqa: F401  (this experiment's reader, loaded first)

if "ev5" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("ev5", PATH)
    _m = importlib.util.module_from_spec(_spec)
    sys.modules["ev5"] = _m
    _spec.loader.exec_module(_m)
    while os.path.dirname(PATH) in sys.path:
        sys.path.remove(os.path.dirname(PATH))
ev5 = sys.modules["ev5"]
assert sys.modules["edits"].__file__ == os.path.join(HERE, "edits.py")
