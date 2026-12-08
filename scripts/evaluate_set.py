import sys,json
from metrics import evaluate
# Keep stdout JSON-only even if dependencies emit informational output.
import contextlib
with contextlib.redirect_stdout(sys.stderr):
    rows=evaluate(sys.argv[1],sys.argv[2])
print(json.dumps(rows,allow_nan=False))
