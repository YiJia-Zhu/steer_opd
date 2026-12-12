"""Run CPU-only numerical checks using the same code as the five-way study."""

from types import SimpleNamespace

import torch
from axes import apply_axis, directions, gate, unit
from update import backward


class Toy(torch.nn.Module):
    # Tied table receives gradients from both the token lookup and the output projection.
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(12, 32, bias=False)
        self.is_gradient_checkpointing = False

    def model(self, input_ids, use_cache):
        return SimpleNamespace(last_hidden_state=self.lm_head.weight[input_ids])


def check_backward():
    from torch.nn.functional import cross_entropy

    torch.manual_seed(42)
    model = Toy()
    n = 1119
    denom = n + 77
    ids = torch.randint(32, (n + 9,))
    adv = torch.randn(n)
    adv[::7] = 0
    row = dict(tokens=ids, old=torch.zeros(n), mask=adv != 0, adv={"test": adv})
    actual = backward(model, row, "test", denom)
    got = model.lm_head.weight.grad.clone()
    model.zero_grad()
    h = model.model(ids[:-1], False).last_hidden_state[-n:]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model.lm_head(h)
    obj = (
        cross_entropy(logits.float(), ids[-n:], reduction="none") * adv
    ).sum() / denom
    obj.backward()
    expected = model.lm_head.weight.grad
    err = float((got - expected).norm() / expected.norm())
    torch.testing.assert_close(obj.detach(), actual[0], rtol=1e-5, atol=1e-6)
    assert err < 0.005
    print("Tied gradient relative error vs end-to-end BF16", err)


def check_projection():
    torch.manual_seed(42)
    h = torch.randn(100, 32)
    g = unit(torch.randn(32)) * 0.2
    p = unit(torch.randn(32))
    for absent in (None, torch.zeros_like(p)):
        r, z, event = directions(g, absent)
        assert event == "no_history" and torch.equal(g, r) and torch.equal(g, z)
    x = torch.eye(32)[0]
    zero, _, event = directions(x, x)
    assert event == "zero_residual" and torch.equal(apply_axis(h, zero, 0.2), h)
    r, z, event = directions(g, p)
    assert event == "history" and abs(float(r @ p)) < 1e-6
    torch.testing.assert_close(z.norm(), r.norm())
    torch.testing.assert_close(z @ g, r @ g)
    torch.testing.assert_close(r.norm() ** 2 + (g @ p) ** 2, g.norm() ** 2)
    w = gate(h, r)
    torch.testing.assert_close(
        w, torch.tanh(15 * (unit(h) * r).sum(-1, keepdim=True)).relu()
    )
    assert (w > 0).any() and (w == 0).any()
    v = apply_axis(h, r, 0.2)
    torch.testing.assert_close(v.norm(dim=1), h.norm(dim=1))
    torch.testing.assert_close(v[w[:, 0] == 0], h[w[:, 0] == 0])
    assert torch.all((unit(v) @ r) <= (unit(h) @ r) + 1e-6)
    print("Direction, gate, rotation, random axis and fallbacks passed.")


if __name__ == "__main__":
    check_projection()
    check_backward()
