"""Check published scorer archives byte-for-byte with both native vocabularies."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from steer_opd.compass_alignment import ByteLevelCodec
from steer_opd.resumable_core import atomic_json
from v76_paths import ROOT, MODELS


def inspect(folder, codecs):
    (manifest,) = folder.glob('?' * 64 + '.json')
    descriptor = json.loads(manifest.read_text())['payload']
    npz = folder / Path(descriptor['path']).name
    assert sha256(npz.read_bytes()).hexdigest() == descriptor['sha256']
    with np.load(npz) as z:
        meta = json.loads(z['metadata_utf8'].tobytes())
        keys = [
            'aligned_student_ids',
            'aligned_teacher_ids',
            'response_utf8',
            'source_token_ids',
            'native_teacher_token_ids',
            'unit_ranges',
            'unit_bytes',
            'unit_valid',
            'alignment_mask',
        ]
        data = {k: np.split(z[k], z[k + '_offsets'][1:-1]) for k in keys}
    counts = Counter()
    for i, item in enumerate(meta['rows']):
        display = data['response_utf8'][i].tobytes()
        ranges = data['unit_ranges'][i]
        bounds = data['unit_bytes'][i]
        valid = data['unit_valid'][i]
        text = bounds[:, 1] > bounds[:, 0]
        # A truncated UTF-8 code point is escaped only in the saved display text.
        # Recover bytes independently, then validate the hash, display and mask.
        source = data['source_token_ids'][i]
        n = len(source)
        while n and source[n-1] in codecs['student'][0].eos:
            n -= 1
        raw = codecs['student'][0].bytes(source[:n])
        assert sha256(raw).hexdigest() == item['alignment']['response_utf8_sha256']
        invalid = item['alignment'].get('invalid_utf8')
        if invalid:
            assert raw.decode('utf-8',errors='backslashreplace').encode('utf-8') == display
            counts['invalid_utf8_bytes'] += invalid['bytes']
            for start,end in invalid['byte_ranges']:
                overlap = (bounds[:,0]<end)&(bounds[:,1]>start)
                assert overlap.any() and not valid[overlap].any()
        else:
            assert display == raw
        counts.update(trajectories=1, bytes=len(raw), units=len(bounds), valid=int(valid.sum()))
        for j, role in enumerate(meta['alignment_roles']):
            codec, widths = codecs[role]
            ids = data[f'aligned_{role}_ids'][i]
            assert codec.mapping_sha256 == item['alignment']['tokenizer_mapping_sha256'][role]
            if role == 'student':
                source = data['source_token_ids'][i]
                assert np.array_equal(source[: len(ids)], ids)
                assert all(k in codec.eos for k in source[len(ids) :])
                counts['unscored_terminal'] += len(source) - len(ids)
                assert int(data['alignment_mask'][i].sum()) == int(np.diff(ranges[valid, j], axis=1).sum())
            else:
                assert np.array_equal(ids, data['native_teacher_token_ids'][i])
            n = int(ranges[text, j, 1].max()) if text.any() else 0
            assert codec.bytes(ids[:n]) == raw
            offsets = np.r_[0, np.cumsum(widths[ids[:n]])]
            assert np.array_equal(offsets[ranges[text, j]], bounds[text])
            assert all(k in codec.eos for k in ids[n:])
        counts['one_to_one'] += int((((ranges[:, :, 1] - ranges[:, :, 0]) == 1).all(axis=1) & valid).sum())
    return counts


def run(key, folders):
    codecs = {}
    for role, path in [
        ('student', 'assets/models/' + MODELS[key]),
        ('teacher', 'assets/metadata/Qwen3.5-35B-A3B'),
    ]:
        codec = ByteLevelCodec(AutoTokenizer.from_pretrained(ROOT / path, local_files_only=True))
        widths = np.zeros(codec.support_size, dtype=int)
        for k, v in codec.raw.items():
            widths[k] = len(v)
        codecs[role] = (codec, widths)
    report = {}
    for folder in folders:
        paths = (
            [folder]
            if (folder / 'outcomes.json').exists()
            else sorted(f.parent for f in folder.glob('??/outcomes.json'))
        )
        assert paths
        counts = sum((inspect(p, codecs) for p in paths), Counter())
        report[str(folder.relative_to(ROOT) if folder.is_absolute() else folder)] = dict(
            batches=len(paths), **counts
        )
        print(folder, counts, flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=MODELS)
    p.add_argument('folders', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    atomic_json(args.output, run(args.key, args.folders))
