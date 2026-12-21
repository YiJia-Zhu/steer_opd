"""One result advantage plus a divergence over a fixed, byte-matched candidate set."""
import math
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def contribution(logits, labels, reward, pos, ids, teacher, criterion="reverse"):
    logits = logits.float()
    cost = F.cross_entropy(logits, labels, reduction="none")
    if criterion == "js_both":
        # 2 JS(delta_y, p) / log(2) on the native vocabulary, including the suffix and EOS.
        # The p_y dependence is differentiated, so no detached score is needed.
        p = (-cost).exp()
        cost = 2. - (p*cost+(1+p)*p.log1p())/math.log(2.)
        criterion = "js_cold"
    ce = torch.dot(cost, reward)
    # Use paired advanced indexing, avoiding a second full vocabulary activation.
    selected = logits[pos[:, None], ids]
    with torch.no_grad():
        log_mass = selected.logsumexp(-1) - logits.logsumexp(-1)[pos]
        mass = log_mass.exp()
    scores = teacher.detach().float()
    if criterion == "js_cold":
        # Candidate membership and the result term stay in the original logit units.
        selected, scores = selected / .7, scores / .7
    lp = F.log_softmax(selected, dim=1)
    target = F.log_softmax(scores, dim=1)
    if criterion == "reverse":
        value = lp.exp()*(lp-target)
    elif criterion == "prior":
        # The priors come from the two full-vocabulary probabilities of membership in K.
        # Only the student conditional distribution is differentiated.
        with torch.no_grad():
            ls = log_mass[:, None]
            lt = teacher.detach().float().logsumexp(-1, keepdim=True)
        mix = torch.logaddexp(ls+lp, lt+target)-torch.logaddexp(ls, lt)
        terms = ls.exp()*lp.exp()*(lp-mix)+lt.exp()*target.exp()*(target-mix)
        return ce + .5*terms.sum()
    elif criterion in ("js", "js4", "js_half", "js_cold"):
        mix = torch.logaddexp(lp, target) - math.log(2.)
        # T cancels the 1/T in the logit derivative while retaining the distribution change.
        scale = {"js": .5, "js4": 2., "js_half": .25, "js_cold": .25*.7}[criterion]
        value = scale*(lp.exp()*(lp-mix)+target.exp()*(target-mix))
    elif criterion == "js_skew":
        # GKD's beta is the teacher prior. Match the curvature of half JS at equality.
        beta = .9
        mix = torch.logaddexp(lp+math.log1p(-beta), target+math.log(beta))
        value = (lp.exp()*(lp-mix)/beta+target.exp()*(target-mix)/(1-beta))/8
    else:
        raise ValueError(criterion)
    return ce + torch.dot(mass, value.sum(-1))


def chunks(n, support, width=1024, *, horizon=8192):
    if support is None:
        pos = torch.empty(0, dtype=torch.long)
        ids = torch.empty((0, 16), dtype=torch.long)
        tp = torch.empty((0, 16), dtype=torch.float32)
    else:
        pos, ids, tp = support["positions"].long(), support["ids"].long(), support["teacher"]
        if (not (pos.ndim == 1 and ids.shape == tp.shape == (len(pos), 16)) or not len(pos)
                or not torch.isfinite(tp).all() or pos[0] < 0 or pos[-1] >= min(n-1, horizon)
                or not (pos.diff() > 0).all() or not (ids >= 0).all()
                or not (ids.sort(-1).values.diff(dim=1) > 0).all()):
            raise ValueError("Invalid shared candidate packet")
    for i in range(0, n, width):
        mask = (pos >= i) & (pos < i+width)
        yield slice(i, i+width), pos[mask]-i, ids[mask], tp[mask]


def backward(model, rows, advantages, denominator, supports, criterion="reverse", *, horizon=8192):
    if not supports or not set(supports) <= set(range(len(rows))):
        raise ValueError("Unbound shared candidates")
    model.zero_grad(set_to_none=True)
    scale = getattr(model.config, "logits_scaling", 1.)

    def project(hidden, *args):
        return contribution(model.lm_head(hidden)/scale, *args, criterion=criterion)

    for i, (r, weights) in enumerate(zip(rows, advantages, strict=True)):
        if i not in supports and not weights.any():
            continue
        p, y = r["prompt_token_ids"], r["token_ids"]
        x = torch.tensor([p+y], device="cuda")
        labels = x[0, len(p):]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, len(p)-1:-1]
            assert len(h) == len(weights) == len(y)
            pieces = [checkpoint(project, h[sl], labels[sl], weights[sl].cuda(), pos.cuda(),
                                 ids.cuda(), tp.cuda(), use_reentrant=False)
                      for sl, pos, ids, tp in chunks(len(y), supports.get(i), horizon=horizon)]
            loss = sum(pieces) / denominator
        loss.backward()
