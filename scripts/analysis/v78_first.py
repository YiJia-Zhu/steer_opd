"""Compute original-student top-16 and teacher scores in a single allocation."""
from pathlib import Path
import subprocess
import sys

import torch

from v77_train import fingerprint
from v78_resident import layout
from v78_support_worker import collect


def run(key):
    model = layout(key)
    root = Path("local/v77")
    folder = root/key/"u78_shared"
    task = torch.load(folder/"choose1.pt", weights_only=True, map_location="cpu")
    if task["step"] != 1 or task["key"] != key or task["source"] != fingerprint(folder.parent/"vanilla/step1.pt"):
        raise ValueError("Unexpected base rollout")
    query = folder/"query1.pt"
    stats = folder/"support1.pt"
    if not (query.exists() and stats.exists()):
        collect(task, model, folder, .75)
    support = torch.load(stats, weights_only=True, map_location="cpu")
    if (support["query"] != fingerprint(query) or support["source"] != task["source"]
            or support["model"] != task["model"]):
        raise ValueError("Mismatched student selection")


if __name__ == "__main__":
    key = sys.argv[1]
    layout(key)
    # Release CUDA completely before loading the MoE teacher.
    if sys.argv[2:] == ["--select"]:
        run(key)
    elif len(sys.argv) == 2:
        subprocess.run([sys.executable, __file__, key, "--select"], check=True)
        subprocess.run(["bash", "local/v77/v78_support.sh", "teacher", "--fraction", ".96",
                        Path("local/v77")/key/"u78_shared/query1.pt"], check=True)
    else:
        raise ValueError("Unexpected arguments")
