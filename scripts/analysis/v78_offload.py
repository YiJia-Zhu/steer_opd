"""Run an unmodified update worker with large saved activations temporarily on host."""
from hashlib import sha256
from pathlib import Path
import runpy
import sys

import torch


class SavedActivations:
    def __init__(self, min_bytes=64 << 20):
        self.min_bytes = min_bytes
        self.stored = 0
        self.loaded = 0

    def pack(self, x):
        # Only move [batch, sequence, hidden] activations. Do not copy parameters.
        if (x.ndim == 3 and x.is_floating_point() and x.is_contiguous()
                and x.numel()*x.element_size() >= self.min_bytes):
            self.stored += x.numel()*x.element_size()
            return x.device, x.detach().to("cpu", copy=True)
        return None, x.detach()

    def unpack(self, entry):
        device, value = entry
        if device is None:
            return value
        self.loaded += value.numel()*value.element_size()
        return value.to(device)

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)


if __name__ == "__main__":
    worker = Path(sys.argv.pop(1)).resolve(strict=True)
    if worker.name != "v77_worker.py" or Path(sys.argv[1]).name not in {"step1.pt", "step2.pt"}:
        raise ValueError("Only training packets are supported")
    sys.path.insert(0, str(worker.parent))
    print("offload", sha256(Path(__file__).read_bytes()).hexdigest(), worker, flush=True)
    saved = SavedActivations()
    try:
        with saved.hooks():
            runpy.run_path(str(worker), run_name="__main__")
    finally:
        print("offload bytes stored", saved.stored, "loaded", saved.loaded, flush=True)
