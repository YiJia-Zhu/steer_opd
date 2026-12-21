"""Contrast training candidate temperatures on the same student prefixes."""
import torch

from v77_stage import BASE, MODELS, read, sha
from v78_stage import outcome
from v78_support_report import direction


def softened(s, t, student_temp, teacher_temp):
    """Negative derivative of student_temp times half JS. The original mass stays fixed."""
    if student_temp <= 0 or teacher_temp <= 0:
        raise ValueError("Temperature must be positive")
    p = (s.double()/student_temp).log_softmax(-1)
    q = (t.double()/teacher_temp).log_softmax(-1)
    mass = s.double().logsumexp(-1, keepdim=True).exp()
    return .25*mass*direction(p, torch.logaddexp(p, q))


def variants(s, t):
    # Temperature squared is used only for the historical scale diagnostic.
    from v78_js_mass import directions

    def shift(a, b):
        p = (s/a).log_softmax(-1)+s.logsumexp(-1, keepdim=True)
        diagnostic = .5*a*directions(p, t/b)[0]
        torch.testing.assert_close(diagnostic/a, softened(s, t, a, b), atol=1e-11, rtol=1e-9)
        return diagnostic

    return dict(half=shift(1., 1.), cold=shift(.7, .7), warm=shift(1/.7, 1/.7),
                sharp_teacher=shift(1., .7), sharp_student=shift(.7, 1.))


def verify_cold(folder, step, receipt=None):
    arm = folder.name
    if arm not in ("u78_cold", "u78_both", "u78_loo"):
        raise ValueError("Unknown temperature experiment")
    packet = torch.load(folder/f"step{step}.pt", map_location="cpu", weights_only=True)
    grade = (folder.parent if step == 1 else folder)/f"grades{step}.json"
    g, denom = outcome(read(grade)["flags"], packet["rows"])
    scale = 4./3. if arm == "u78_loo" else 1.
    if (packet["arm"] != arm or packet["step"] != step or packet["grades"] != sha(grade)
            or packet["lr"] != 1.e-5 or packet["denominator"] != denom
            or not all(torch.equal(x, y*scale) for x, y in zip(packet["weights"], g, strict=True))
            or not packet["support"] or any(int(v["positions"][-1]) >= min(8192, len(packet["weights"][i])-1)
                                            for i, v in packet["support"].items())):
        raise ValueError("Wrong temperature experiment inputs")
    if step == 1:
        reference = "u78_cold" if arm in ("u78_both", "u78_loo") else "u78_half"
        ref = torch.load(folder.parent/reference/"step1.pt", map_location="cpu", weights_only=True)
        if (any(packet[field] != ref[field] for field in ("rows", "grades", "support_sources", "denominator", "lr"))
                or packet["support"].keys() != ref["support"].keys()
                or not all(torch.equal(w, v) for w, v in zip(g, ref["weights"], strict=True))):
            raise ValueError("Unmatched JS reference")
        for i, item in packet["support"].items():
            other = ref["support"][i]
            if item.keys() != other.keys() or any(not torch.equal(x, other[k]) for k, x in item.items()):
                raise ValueError("Modified first-batch candidates")
    src = BASE/arm/"src"
    criterion = "js_both" if arm == "u78_both" else "js_cold"
    outcome_loss = "normalized_js" if arm == "u78_both" else None
    if receipt is not None and (
            receipt.get("candidate_temperature") != .7 or receipt["criterion"] != criterion
            or receipt.get("reward_baseline") != ("other_three" if arm == "u78_loo" else None)
            or receipt.get("outcome_loss") != outcome_loss
            or receipt["denominator"] != denom or receipt["lr"] != packet["lr"]
            or receipt["optimizer_source"] != sha(src/"v77_train.py")
            or receipt["backward_source"] != sha(src/"v78_shared_loss.py")):
        raise ValueError("Wrong temperature or training worker")


if __name__ == "__main__":
    from v78_standardize import audit
    torch.set_num_threads(4)
    for k in MODELS:
        audit(k, variants_for=variants, output="temps1.json")
