"""Compute the median of local shifts from a cross-family and a privileged student view."""
import torch


def consensus(external, private):
    """Median of (0, external, private), including exact zero in a disagreement."""
    if external.shape != private.shape or not torch.isfinite(external).all() or not torch.isfinite(private).all():
        raise ValueError('Expected finite shifts on the same student actions')
    return torch.stack((torch.zeros_like(external), external.detach(), private.detach())).median(dim=0).values


def reference_question(question, answer):
    if not str(answer).strip():
        raise ValueError('Missing reference')
    return question + '\nReference final answer: ' + str(answer).strip() + '.'


@torch.no_grad()
def reference_scores(model, rows, prompts):
    """Score the exact response under the shifted prompt, before any parameter update."""
    model.eval()
    scores = []
    for r, prompt in zip(rows, prompts, strict=True):
        ids = torch.tensor([prompt+r['token_ids']], device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(prompt)-1:-1]
            pieces = []
            for j in range(0, len(h), 512):
                z = model.lm_head(h[j:j+512]).float()
                y = ids[0,len(prompt)+j:len(prompt)+j+512]
                pieces.append(-torch.nn.functional.cross_entropy(z, y, reduction='none'))
        scores.append(torch.cat(pieces).cpu())
    return scores
