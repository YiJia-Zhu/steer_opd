"""Remove many-token alignment spans while keeping each branch and its denominator fixed."""

import json
from pathlib import Path

import numpy as np
import torch

from v7_batch import gather

from v76_paths import FIRST as ARCHIVES


def aligned_positions(data):
    """Locate scored actions on normally ended rows, including any shared EOS."""
    (path,) = [p for p in ARCHIVES.values() if (p / (data['binding'] + '.json')).exists()]
    rows = gather(path)
    manifest = json.loads((path / (data['binding'] + '.json')).read_text())
    with np.load(path / Path(manifest['payload']['path']).name) as z:
        aligned = np.split(z['alignment_mask'].astype(bool), z['alignment_mask_offsets'][1:-1])
    for row, stored, mask in zip(rows, data['rows'], aligned, strict=True):
        if row['token_ids'] != stored['token_ids'] or len(mask) != len(row['token_ids']):
            raise ValueError('Mismatched alignment mask in frozen pilot')
        yield torch.from_numpy(mask)


def one_to_one(data, arm):
    source = arm.removesuffix('_one')
    assert source in ('reverse', 'vanilla') and arm.endswith('_one')
    (path,) = [p for p in ARCHIVES.values() if (p / (data['binding'] + '.json')).exists()]
    rows = gather(path)
    manifest = json.loads((path / (data['binding'] + '.json')).read_text())
    labels = json.loads((path / 'outcomes.json').read_text())['rows']
    weights, count = data['routed'][source]
    with np.load(path / Path(manifest['payload']['path']).name) as z:
        roles = json.loads(z['metadata_utf8'].tobytes())['alignment_roles']
        assert set(roles) == {'student', 'teacher'}
        spans = z['unit_ranges']
        selected = (spans[:, :, 1] - spans[:, :, 0] == 1).all(axis=1) & z['unit_valid'].astype(bool)
        offsets, source_offsets = z['unit_ranges_offsets'], z['source_token_ids_offsets']
        alignment = z['alignment_mask'].astype(bool)
        unit = z['student_to_unit']
    result = []
    for i, (w, r, label, stored) in enumerate(zip(weights, rows, labels, data['rows'], strict=True)):
        assert r['token_ids'] == stored['token_ids'] and r['student_sha256'] == label['sha256']
        if source == 'reverse' and not label['wrong']:
            result.append(w)
            continue
        sl = slice(source_offsets[i], source_offsets[i + 1])
        valid = alignment[sl]
        keep = np.zeros_like(valid)
        index = unit[sl][valid]
        assert (index >= 0).all() and (index + offsets[i] < offsets[i + 1]).all()
        keep[valid] = selected[index + offsets[i]]
        assert not w[~torch.from_numpy(valid)].any()
        result.append(w * torch.from_numpy(keep))
    return result, count
