"""Fail closed before training: verify approved files and session-level splits."""
import csv
import hashlib
from pathlib import Path


def preflight(video_root, ledger_path, *, pilot=False):
    root = Path(video_root).resolve()
    groups, digests, splits = {}, {}, set()
    with Path(ledger_path).open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            name, digest, group, split, approval, record = (
                row[k].strip() for k in ('video', 'sha256', 'session_group', 'split', 'commercial_approval', 'permission_record')
            )
            if approval != 'approved' or not record or not group:
                raise ValueError(f'{name}: commercial approval and provenance required')
            if split not in ('train', 'val', 'test'):
                raise ValueError(f'{name}: invalid split')
            if not name or Path(name).name != name:
                raise ValueError('video must be a basename')
            path = (root / name).resolve()
            if path.parent != root or not path.is_file():
                raise ValueError(f'{name}: missing or unsafe source file')
            with path.open('rb') as src:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: src.read(1024 * 1024), b''):
                    hasher.update(chunk)
                actual = hasher.hexdigest()
            if digest != actual:
                raise ValueError(f'{name}: source checksum mismatch')
            if digest in digests:
                raise ValueError(f'{name}: duplicate source bytes')
            digests[digest] = name
            if groups.setdefault(group, split) != split:
                raise ValueError(f'{name}: session leakage')
            splits.add(split)
    if pilot:
        if splits != {'train'} or len(groups) != 1:
            raise ValueError('Pilot requires exactly one training session and no evaluation rows')
    elif splits != {'train', 'val', 'test'}:
        raise ValueError('independent train, val and test groups required')
    return {'videos': len(digests), 'session_groups': len(groups)}


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('video_root')
    p.add_argument('ledger')
    a = p.parse_args()
    print(preflight(a.video_root, a.ledger))
