"""Select 8K teacher successes within the frozen OPD split, preserving source order."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/opd'
LIMIT = 8192
BATCH = 32


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path, expected=None):
    if expected is not None and sha(path) != expected:
        raise ValueError(f'Source digest changed: {path}')
    with path.open() as f:
        return json.load(f)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def select(questions, references, model_id):
    eligible = []
    for q in questions:
        r = references[q['id']]
        if (r['model_content_id'] != model_id or r['steering'] is not False
                or r['finish_reason'] != 'stop' or r['stop_reason'] == 'repetition_detected'
                or any(q[k] != r[k] for k in ('id', 'question', 'answer', 'question_hash'))
                or not r['token_ids'] or not r['text']):
            raise ValueError(f"Unexpected teacher reference for {q['id']}")
        if len(r['token_ids']) <= LIMIT:
            eligible.append(q)
    return eligible


def main():
    splits = DATA / 'dapo_tpass_splits_manifest_v1.json'
    meta = read(splits)
    src = ROOT / meta['opd_train_dir']
    # The verified OPD membership already applies graded_correct to these exact responses.
    questions = read(src / 'questions_source.json', meta['opd_questions_sha256'])
    ids = read(src / 'train_ids.json', meta['opd_train_ids_sha256'])['train_ids']
    if ids != [q['id'] for q in questions] or len(set(ids)) != meta['opd_train_questions']:
        raise ValueError('Frozen OPD question order or membership changed')
    for other in meta['zero_overlap_verified_against']:
        held_out = read(ROOT / other / 'questions_source.json')
        for key in ('id', 'question_hash'):
            if {q[key] for q in questions}.intersection(q[key] for q in held_out):
                raise ValueError(f'Overlap with {other} on {key}')

    records = read(ROOT / meta['teacher_reference_rollouts'], meta['teacher_reference_sha256'])
    refs = {r['id']: r for r in records}
    if len(refs) != len(records):
        raise ValueError('Duplicate teacher responses')
    eligible = select(questions, refs, meta['teacher_model_content_id'])
    n = len(eligible) // BATCH * BATCH
    if n < 1024:
        raise ValueError('Insufficient questions for 32 steps')
    kept = eligible[:n]
    kept_ids = [q['id'] for q in kept]
    dest = DATA / f'dapo_tpass_le8k_n{n}_opd_train_v1'
    with TemporaryDirectory(dir=DATA) as stage:
        temp = Path(stage)
        write(temp / 'questions_source.json', kept)
        qsha = sha(temp / 'questions_source.json')
        write(temp / 'train_ids.json', dict(schema='all_training_questions_v1', train_ids=kept_ids,
              seed=42, source_sha256=qsha, uses_test=False, scope=f'dapo_opd_teacher_pass_le8k_train_{n}'))
        # Provide SFT-compatible references for auditing. OPD only consumes questions and IDs.
        with (temp / 'opd_teacher_le8k.jsonl').open('w') as stream:
            for q in kept:
                r = refs[q['id']]
                row = {key: r[key] for key in ('id', 'question', 'answer', 'model', 'model_content_id')}
                row.update(response=r['text'], teacher_token_count=len(r['token_ids']))
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        manifest = dict(schema='dapo_tpass_opd_teacher_le8k_v1',
                        source_split=str(splits.relative_to(ROOT)), source_split_sha256=sha(splits),
                        source_opd_pool=meta['opd_train_dir'], source_questions=len(ids),
                        teacher_reference_rollouts=meta['teacher_reference_rollouts'],
                        teacher_reference_sha256=meta['teacher_reference_sha256'],
                        teacher_model_content_id=meta['teacher_model_content_id'],
                        inherited_filter=meta['filter_rule'], max_teacher_tokens=LIMIT,
                        length_field='len(token_ids)', eligible=len(eligible),
                        excluded_over_limit=len(ids)-len(eligible), batch_size=BATCH,
                        reserved_tail_ids=[q['id'] for q in eligible[n:]], train_questions=n,
                        output_dir=str(dest.relative_to(ROOT)), order='source_order',
                        overlap_with_original_first_1024=len(set(kept_ids[:1024]) & set(ids[:1024])),
                        zero_overlap_verified_against=meta['zero_overlap_verified_against'],
                        sha256={f.name: sha(f) for f in sorted(temp.iterdir())})
        write(temp / 'opd_teacher_le8k_manifest.json', manifest)
        if dest.exists():
            if any(not (dest/f.name).is_file() or sha(f) != sha(dest/f.name) for f in temp.iterdir()):
                raise ValueError(f'Refusing to overwrite a different pool at {dest}')
        else:
            temp.rename(dest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
