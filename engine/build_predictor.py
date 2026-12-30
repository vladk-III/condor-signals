"""Regenerates predictor.py from the Colab notebook: python build_predictor.py Options_Dashboard.ipynb

predictor.py is the notebook's own code -- sections 1 to 7g, i.e. everything
before the Dash layout -- so the app forecasts and trades exactly like the
notebook. Don't edit predictor.py by hand; edit the notebook and re-run this.
"""
import json
import os
import sys

nb = json.load(open(sys.argv[1]))
cell = max(("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"), key=len)
head, found, _ = cell.partition("# 8. DASH APP\n")
assert found, "couldn't find the '# 8. DASH APP' section"
lines = [ln for ln in head.rstrip().removesuffix("# " + "-" * 57).splitlines() if not ln.startswith("!")]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictor.py")
open(out, "w").write("\n".join(lines).rstrip() + "\n")
print(f"wrote {out}: {len(lines)} lines")
