"""Compare forward and generalized JS on the exact first-batch candidate set."""
import math
import torch
from v77_stage import MODELS, read, sha
from v78_js_mass import directions
from v78_standardize import audit
from v78_support_report import direction


def tilted(s, t, beta):
    """Negative derivative of JS_beta(T,S) / (8 beta (1-beta)), with both limits."""
    if s.shape != t.shape or s.ndim != 2 or not 0 <= beta <= 1:
        raise ValueError("Bad inputs for generalized JS")
    p, q = s.double().log_softmax(-1), t.double().log_softmax(-1)
    mass = s.double().exp().sum(-1, keepdim=True)
    if beta == 0:
        return mass*(q.exp()-p.exp())/8
    if beta == 1:
        return mass*direction(p, q)/8
    mix = torch.logaddexp(p+math.log1p(-beta), q+math.log(beta))
    return mass*direction(p, mix)/(8*beta)


def alternatives(s, t):
    return dict(half=.5*directions(s, t)[0], skew=tilted(s, t, .1), forward=tilted(s, t, 0.),
                reverse_skew=tilted(s, t, .9), reverse=tilted(s, t, 1.))


def verify_skew(folder, step, meta):
    from v78_stage import outcome
    path = (folder.parent if step == 1 else folder)/f"grades{step}.json"
    packet = torch.load(folder/f"step{step}.pt", weights_only=True, map_location="cpu")
    target, denom = outcome(read(path)["flags"], packet["rows"])
    if (packet["arm"] != "u78_skew" or packet["step"] != step or packet["grades"] != sha(path)
            or packet["lr"] != 1.e-5 or meta["denominator"] != denom or packet["denominator"] != denom
            or meta.get("horizon", 8192) != 8192 or meta["criterion"] != "js_skew"
            or not all(torch.equal(x, y) for x, y in zip(packet["weights"], target, strict=True))
            or any(int(v["positions"][-1]) >= 8192 for v in packet["support"].values())):
        raise ValueError("Wrong JS skew inputs or outcome objective")


if __name__ == "__main__":
    torch.set_num_threads(3)
    for key in MODELS:
        audit(key, variants_for=alternatives, output="skew1.json")
