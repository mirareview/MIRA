"""Paper metrics: item-first aggregation; dimension-macro across final columns."""

from statistics import mean
import math

DIMS = [
    "style",
    "instrumentation_vocal",
    "mood",
    "rhythm",
    "harmony_melody",
    "structure_energy",
    "production_texture",
]
COLUMNS = ["Style", "I/V", "Mood", "Rhythm", "H/M", "S/E", "P/T"]


def aggregate(items, rows):
    if not items:
        raise ValueError("No evaluation items")
    ids = [x["id"] for x in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate benchmark IDs")
    indexed = {(r["id"], r["rubric_index"]): r for r in rows}
    expected = {(x["id"], i) for x in items for i in range(len(x["groundtruth"]))}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("Missing, duplicate or unexpected rubric scores")
    per_item = []
    for item in items:
        groups = {k: [] for k in ["Overall", "Base", "Comp."] + COLUMNS}
        for j, rubric in enumerate(item["groundtruth"]):
            row = indexed[(item["id"], j)]
            v = float(row["p_yes"])
            if row["rubric"] != rubric or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError("Invalid rubric alignment or probability")
            base = rubric in item["base_groundtruth"]
            comp = rubric in item["reference_groundtruth"]
            if base == comp:
                raise ValueError("Rubric must belong to exactly one source")
            source = "base" if base else "completion"
            if "source" in row and row["source"] != source:
                raise ValueError("Wrong source label")
            ds = [
                col
                for dim, col in zip(DIMS, COLUMNS)
                if rubric in item["dimensions"].get(dim, [])
            ]
            if len(ds) != 1:
                raise ValueError("Rubric must belong to exactly one dimension")
            groups["Overall"].append(v)
            groups["Base" if base else "Comp."].append(v)
            groups[ds[0]].append(v)
        if not groups["Overall"]:
            raise ValueError("Empty GT")
        per_item.append(
            {"id": item["id"], **{k: mean(v) if v else None for k, v in groups.items()}}
        )
    metrics = {
        k: (
            mean(x[k] for x in per_item if x[k] is not None)
            if any(x[k] is not None for x in per_item)
            else None
        )
        for k in ["Overall", "Base", "Comp."] + COLUMNS
    }
    metrics["D-Macro"] = (
        mean(metrics[k] for k in COLUMNS)
        if all(metrics[k] is not None for k in COLUMNS)
        else None
    )
    return {
        "count": len(items),
        "rubrics": len(rows),
        "metrics": metrics,
        "items": per_item,
        "dimension_item_counts": {
            k: sum(x[k] is not None for x in per_item) for k in COLUMNS
        },
        "D-Macro_policy": "equal mean of all seven final dimension means; null if any dimension absent",
    }
