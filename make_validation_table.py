"""Write results/validation_table.csv and .md from the same cases the tests use."""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "tests"))
from cases import CASES, error          # noqa: E402
from references import REFERENCES       # noqa: E402

rows = [(c["id"], c["module"], c["title"], "hand solution", error(c), c["tol"]) for c in CASES]
rows += [(f"R{i}", m, what, ref, f(), tol) for i, (m, ref, what, f, tol) in enumerate(REFERENCES, 1)]
out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)
head = ["ID", "Module", "Case", "Compared with", "Largest difference", "Limit", "Result"]
rows = [[*r[:4], f"{r[4]:.1e}" if r[4] else "0", f"{r[5]:g}", "pass" if r[4] < r[5] else "FAIL"] for r in rows]
with open(out / "validation_table.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([head, *rows])
md = ["| " + " | ".join(r).replace("|H|", "H") + " |" for r in [head, ["---"] * len(head), *rows]]
(out / "validation_table.md").write_text("# Validation table\n\n" + "\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
sys.exit(any(r[-1] == "FAIL" for r in rows))
