"""Freeze unused DAPO questions and bind the single-step V7.6 inputs."""
from hashlib import sha256
import json
from pathlib import Path
from steer_opd.checkpoint_identity import checkpoint_content_id

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/step_6_summary'
PANEL = BASE / 'v76_checks/pilot'


def read(path):
    return json.loads(path.read_text())


def questions():
    train = read(ROOT/'data/opd/dapo_tpass_n10336_opd_train_v1/questions_source.json')
    diag = read(ROOT/'data/opd/dapo_diag_n1024_v1/questions_source.json')
    design = read(BASE/'dapo_v1/style_holdout/design.json')
    excluded = {q['question'] for q in train+diag[:320]}
    blocked = set(design['selected']) | {r['id'] for r in design['natural']}
    qs = [q for q in diag[320:] if q['question'] not in excluded and q['id'] not in blocked]
    assert len(qs) == len({q['question'] for q in qs}) == len({q['id'] for q in qs}) == 100
    return qs


def reserve_questions():
    """Use only the unassigned end of the original DAPO split, without teacher outcome filtering."""
    meta = read(ROOT / 'data/opd/dapo_splits_manifest_v1.json')
    source = ROOT / meta['source_campaign'] / 'data/questions_source.json'
    assert sha256(source.read_bytes()).hexdigest() == meta['source_questions_sha256']
    excluded = {row['id'] for row in meta['excluded_long_prompts']}
    rows = sorted((q for q in read(source) if q['id'] not in excluded), key=lambda q: q['id'])
    over = meta['overflow_unassigned_16384_end']
    selected = rows[slice(*over['range'])]
    ids = [q['id'] for q in selected]
    assert sha256(json.dumps(ids).encode()).hexdigest() == over['ids_sha256']
    assert len(set(ids)) == len({q['question'] for q in selected}) == over['count'] == 115
    for split in ('probe_1024', 'diag_1024', 'train_14336'):
        info = meta['splits'][split]
        file = ROOT / info['path'] / 'questions_source.json'
        assert sha256(file.read_bytes()).hexdigest() == info['questions_sha256']
        other = read(file)
        for attr in ('id', 'question'):
            assert {q[attr] for q in selected}.isdisjoint(q[attr] for q in other)
    return selected


def prepare(panel=PANEL, start=0, size=32, *, reserve=False):
    panel.mkdir(exist_ok=True)
    qs = (reserve_questions() if reserve else questions())[start:start+size]
    assert len(qs)==size
    weights = BASE/'v76_checks/controls/inputs.pt'
    model = checkpoint_content_id(ROOT/'assets/models/Qwen3-4B')
    assert model == read(BASE/'v7/quick_pair.json')['training_conditions']['models']['student']
    meta = dict(model=model,sha=sha256(weights.read_bytes()).hexdigest(),
                qset=[dict(id=f'q{i:03d}',question=q['question'],answer=q['answer']) for i,q in enumerate(qs)])
    for name, data in [('ids.json',[q['id'] for q in qs]),('items.json',meta)]:
        path=panel/name
        if path.exists():
            assert read(path)==data
        else:
            with path.open('x') as f:
                json.dump(data,f,ensure_ascii=False,indent=1)
    print('DAPO', size, meta['sha'],model)


if __name__=='__main__':
    prepare()
