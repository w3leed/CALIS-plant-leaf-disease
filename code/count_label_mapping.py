"""Count how the binary healthy/diseased rule labels every image of the target datasets.

For each dataset this reports the total number of images and how many were labeled by a matched
"healthy" token, by a matched disease token, or by the healthy fallback (Table "label mapping" in
the manuscript). It also prints the per-directory breakdown used for the class-level validation
and checks the "unhealthy" case.

The rule is imported from cross_dataset.py, so the counts always describe the released code.
Only directory and file names are read; no image is opened, and no model is needed.

Usage:
    python count_label_mapping.py                      # downloads the datasets with kagglehub
    python count_label_mapping.py PlantDoc=/path/a RoCoLe=/path/b BRACOL=/path/c
"""

import sys
from collections import Counter
from pathlib import Path


def _load_definitions(filename, names):
    """Read top-level constants and functions from a module file without importing it, so that
    counting labels does not require TensorFlow (config.py and cross_dataset.py import it)."""
    import ast
    source = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    namespace = {}
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names) \
                or (isinstance(node, ast.FunctionDef) and node.name in names):
            exec(compile(ast.Module([node], []), filename, "exec"), namespace)
    return [namespace[n] for n in names]


try:
    from config import IMG_EXT
    from cross_dataset import DISEASE_KEYWORDS, TARGET_DATASETS, binary_label_with_source
except ImportError:  # TensorFlow not installed
    (IMG_EXT,) = _load_definitions("config.py", ["IMG_EXT"])
    DISEASE_KEYWORDS, TARGET_DATASETS, binary_label_with_source = _load_definitions(
        "cross_dataset.py", ["DISEASE_KEYWORDS", "TARGET_DATASETS", "binary_label_with_source"])


def rule(path):
    """(label name, "match" or "fallback") for one image, on the same string as index_target."""
    key = (path.parent.name + "/" + path.name).lower()
    label, source = binary_label_with_source(key)
    return ("healthy" if label == 0 else "diseased", source), key


def count(root):
    totals, per_dir = Counter(), Counter()
    unhealthy = both = 0
    for f in Path(root).rglob("*"):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            outcome, key = rule(f)
            totals[outcome] += 1
            per_dir[(f.parent.relative_to(root).as_posix(), outcome)] += 1
            unhealthy += "unhealthy" in key
            both += "healthy" in key and any(k in key for k in DISEASE_KEYWORDS)
    return totals, per_dir, unhealthy, both


def main(argv):
    if argv:
        roots = dict(arg.split("=", 1) for arg in argv)
    else:
        import kagglehub
        roots = {name: kagglehub.dataset_download(slug) for name, slug in TARGET_DATASETS.items()}

    results = {name: count(Path(root)) for name, root in roots.items()}

    print("| Dataset | Total images | Matched healthy | Matched diseased | Fallback healthy |")
    print("|---|---|---|---|---|")
    for name, (c, _, _, _) in results.items():
        print(f"| {name} | {sum(c.values())} | {c[('healthy', 'match')]} | "
              f"{c[('diseased', 'match')]} | {c[('healthy', 'fallback')]} |")

    for name, (_, per_dir, unhealthy, both) in results.items():
        print(f"\n{name}: per-directory labels")
        for (folder, (label, source)), n in sorted(per_dir.items()):
            print(f"  {n:6d}  {label:8s} {source:8s}  {folder}")
        print(f"  paths containing 'unhealthy': {unhealthy}")
        print(f"  paths containing 'healthy' and a disease token: {both}")


if __name__ == "__main__":
    main(sys.argv[1:])
