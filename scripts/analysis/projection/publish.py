"""Copy only aggregate results to the research note, after a complete validation."""

import csv

import torch
from results import all_scores, load
from study import ARMS, OUT, ROOT, read_json

from steer_opd.resumable_core import atomic_json


def main():
    dest = ROOT / "docs/sphvmf"
    study = read_json(OUT / "validation.json")
    assert set(study["updates"]) == set(ARMS)
    v = read_json(OUT / "train17_geometry.json")
    lengths = dict(
        orig=v["g"], raw=0.0, project=v["r"], random=v["random"], weak=v["g"]
    )
    table = [dict(**x, norm=lengths[x["arm"]]) for x in study["geometry"]]
    with (dest / "gate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    with (dest / "estimates.csv").open("w") as f:
        f.write((OUT / "estimates.csv").read_text())
    metrics = {k: v for k, v in study.items() if k not in ("geometry", "estimates")}
    metrics.update(
        teacher_repeat=read_json(OUT / "repeat.json"),
        axis_geometry=v,
        split=read_json(OUT / "audit.json")["history_split_axis_cos_10_50_90"],
    )
    torch.set_num_threads(2)
    train = load("train17_inputs.pt")
    data = read_json(OUT / "all_cases.json")

    def vector(arm):
        return torch.cat([r["adv"][arm][r["mask"]] for r in train["rows"]]).double()

    raw = vector("raw")
    assert len(raw) == train["valid"]
    margins = all_scores(data, "student_raw")["full"]
    subset = [i for i, c in enumerate(data["cases"]) if c["kind"] == "direct"]
    relative = {}
    for arm in ARMS:
        x = vector(arm)
        end = all_scores(data, "student_" + arm)["full"]
        relative[arm] = dict(
            relative_advantage_l2=float((x - raw).norm() / raw.norm()),
            direct_post_margin_mae=float(abs(end[subset] - margins[subset]).mean()),
            direct_disagreements=int(
                ((end[subset] > 0) != (margins[subset] > 0)).sum()
            ),
        )
    metrics["relative_to_no_steering"] = relative
    atomic_json(dest / "validation.json", metrics)


if __name__ == "__main__":
    main()
