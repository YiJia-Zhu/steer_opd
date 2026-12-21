"""Keep a local, content-checked frozen pilot for disjoint evaluation panels."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.resumable_core import atomic_json, read_json


def validate(folder, meta):
    if read_json(folder / 'update.json') != meta or checkpoint_content_id(folder) != meta['model']:
        raise ValueError('Frozen update does not match its receipt')


def preserve(model, dest):
    """Link only completed local weights and configs, never an in-progress update."""
    meta = read_json(dest / 'updated.json')
    if (meta['arm'] != dest.name or meta['arm'] == 'initial' or model.parent != dest.parent
            or not model.name.startswith('pilot_') or model.is_symlink()):
        raise ValueError('Expected a local pilot within the same panel')
    if checkpoint_content_id(model) != meta['model']:
        raise ValueError('Temporary pilot and committed update have different weights')
    target = dest / 'frozen_update'
    if not target.exists():
        with TemporaryDirectory(dir=dest, prefix='.pending_') as tmp:
            stage = Path(tmp) / 'checkpoint'
            stage.mkdir()
            for path in model.iterdir():
                if path.is_file() and not path.is_symlink() and path.suffix in ('.safetensors', '.json'):
                    os.link(path, stage / path.name)
            atomic_json(stage / 'update.json', meta)
            validate(stage, meta)
            stage.rename(target)
    validate(target, meta)
    return target


def reuse(source_panel, dest, packet, student, arm, lr):
    """Only reuse the exact same update, starting weights and frozen packet."""
    from hashlib import sha256

    if (source_panel.parent != dest.parent.parent or source_panel == dest.parent
            or arm != dest.name or arm == 'initial'):
        raise ValueError('Expected a sibling panel of the same student')
    src = source_panel / arm
    meta = read_json(src / 'updated.json')
    signature = sha256(packet.read_bytes()).hexdigest()
    items = read_json(dest.parent / 'items.json')
    if (meta['sha'] != signature or items['sha'] != signature or meta['original'] != items['model']
            or meta['original'] != checkpoint_content_id(student)
            or meta['arm'] != arm or meta['lr'] != lr):
        raise ValueError('Frozen pilot settings changed')
    validate(src / 'frozen_update', meta)
    if (dest / 'updated.json').exists() and read_json(dest / 'updated.json') != meta:
        raise ValueError('Destination already contains another update')
    atomic_json(dest / 'updated.json', meta)
    return src / 'frozen_update'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    dest = parser.parse_args().dest.resolve()
    (model,) = dest.parent.glob('pilot_*')
    print(preserve(model, dest))
