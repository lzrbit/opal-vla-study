"""Pick lr* for the tuned static baseline: the peak LR whose seed-0 Spatial run has the lowest held-out validation loss
at the last update (chosen on validation data only, never on success). Prints the arm name that has lr* as its peak LR
(static for 1e-4, static2x for 2e-4, lr<value> otherwise) and writes the table to $DATA_ROOT/lr_star.json.
    python3 scripts/pick_lr.py
"""
import json
import os
from pathlib import Path

root = Path(os.environ.get("DATA_ROOT", "/data/lzr/NTU-OPAL/v2"))
arms = {"lr5e-5": 5e-5, "static": 1e-4, "static2x": 2e-4, "lr4e-4": 4e-4}
table = {}
for arm, lr in arms.items():
    rows = [json.loads(line) for line in open(root / "runs" / f"e1_spatial_{arm}_s0" / "metrics.jsonl")]
    vals = [r for r in rows if "val_loss" in r]
    last = max(vals, key=lambda r: r["update"])
    table[arm] = {"lr": lr, "update": last["update"], "val_loss": last["val_loss"]}
best = min(table, key=lambda a: table[a]["val_loss"])
(root / "lr_star.json").write_text(json.dumps({"arm": best, "lr": arms[best], "table": table}, indent=1))
for arm, row in table.items():
    print(f"# {arm:9s} lr {row['lr']:.0e}  val_loss at u{row['update']} = {row['val_loss']:.4f}", flush=True)
print(best)
