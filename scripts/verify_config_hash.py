"""Recompute the configuration hash (cfg_hash) of a notebook without running any experiment.

The notebooks identify every FULL result by a hash of their CONFIG dictionary. This script executes only the
first code cells of a notebook (configuration and hash), in a temporary directory, and prints the hash so that
it can be compared with the cfg_hash stored in the result files:

    python scripts/verify_config_hash.py notebooks/M1_MIT_SuperCloud_LSTM_GRU_TCN.ipynb   # expected 5cf3b6826b
    python scripts/verify_config_hash.py notebooks/M2_Frontier_Research_FromScratch.ipynb  # expected e00a4ce782

No data are downloaded and no model is trained.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

nb_path = sys.argv[1]
tmp = tempfile.mkdtemp()
os.environ["M1_BASE_DIR"] = os.path.join(tmp, "m1")
os.environ["M2_BASE_DIR"] = os.path.join(tmp, "m2")
ns = {}
for cell in json.load(open(nb_path, encoding="utf-8"))["cells"]:
    if cell["cell_type"] != "code":
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        exec("".join(cell["source"]), ns)
    if "CFG_HASH" in ns:
        break
print(f"{os.path.basename(nb_path)}: RUN_MODE={ns.get('RUN_MODE')} cfg_hash={ns.get('CFG_HASH')}"
      + (f" data_hash={ns['DATA_HASH']}" if "DATA_HASH" in ns else ""))
