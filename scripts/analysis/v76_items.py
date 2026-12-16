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


def prepare(panel=PANEL, start=0, size=32):
    panel.mkdir(exist_ok=True)
    qs = questions()[start:start+size]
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
