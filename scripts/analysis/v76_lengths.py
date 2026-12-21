"""Summarize teacher input lengths and cross-tokenizer response ratios from immutable requests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def lengths(path):
    with np.load(path) as z:

        def sizes(field):
            return np.diff(z[field + '_offsets'])

        s = sizes('source_token_ids')
        t = sizes('native_teacher_token_ids')
        p = sizes('native_teacher_prompt_token_ids')
        src = [r['source'] for r in json.loads(z['metadata_utf8'].tobytes())['rows']]
    rows = []
    for i, (row, a, b, c) in enumerate(zip(src, s, t, p, strict=True)):
        if a <= 0 or b < 0 or c <= 0:
            raise ValueError('Invalid native lengths')
        tag = 'ungraded'
        if 'sv_student_positive' in row and 'sv_student_negative' in row:
            tag = (
                'positive'
                if row['sv_student_positive']
                else 'negative'
                if row['sv_student_negative']
                else 'invalid'
            )
        rows.append(
            dict(
                batch=path.parent.name,
                i=i,
                student=int(a),
                teacher=int(b),
                prompt=int(c),
                context=int(c + b + 1),
                ratio=float(b / a),
                branch=tag,
            )
        )
    return rows


def distribution(rows):
    def stats(key):
        values = [row[key] for row in rows]
        return dict(
            zip(
                ('p50', 'p90', 'p95', 'p99', 'max'), np.quantile(values, [0.5, 0.9, 0.95, 0.99, 1.0]).tolist()
            )
        )

    return dict(
        n=len(rows),
        ratio=stats('ratio'),
        context=stats('context'),
        teacher_tokens=sum(x['teacher'] for x in rows),
        student_tokens=sum(x['student'] for x in rows),
        above_24576=sum(x['context'] > 24576 for x in rows),
        above_49152=sum(x['context'] > 49152 for x in rows),
    )


def summarize(folder):
    paths = [folder] if (folder / 'outcomes.json').exists() else sorted(folder.glob('[0-9][0-9]'))
    rows, batches = [], []
    for path in paths:
        if not (path / 'outcomes.json').is_file():
            continue
        (manifest,) = path.glob('?' * 64 + '.json')
        desc = json.loads(manifest.read_text())['payload']
        npz = path / Path(desc['path']).name
        if desc['sha256'] != sha256(npz.read_bytes()).hexdigest():
            raise ValueError(f'Corrupt archive at {path}')
        part = lengths(npz)
        labels = json.loads((path / 'outcomes.json').read_text())['rows']
        for x, label in zip(part, labels, strict=True):
            if label['length'] != x['student']:
                raise ValueError('Wrong batch labels')
            tag = 'positive' if label['correct'] else 'negative' if label['wrong'] else 'invalid'
            if x['branch'] not in (tag, 'ungraded'):
                raise ValueError('Saved grade differs from replay')
            x['branch'] = tag
        rows.extend(part)
        batches.append(path.name)
    if not rows:
        raise ValueError('No complete batches found')
    return dict(
        batches=batches,
        all=distribution(rows),
        by_branch={
            tag: distribution([r for r in rows if r['branch'] == tag])
            for tag in sorted({r['branch'] for r in rows})
        },
        overflow=[r for r in rows if r['context'] > 24576],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarize(args.folder)
    print(result['all'], result['by_branch'].get('invalid', {}))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
