import csv
import hashlib
import pytest
from scripts.blur_preflight import preflight


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for i, split in enumerate(('train', 'val', 'test')):
        name = f'{i}.mp4'
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        rows.append(dict(video=name, sha256=hashlib.sha256(data).hexdigest(), session_group=f's{i}', split=split, commercial_approval='approved', permission_record=f'record-{i}'))
    def run():
        ledger = tmp_path / 'ledger.csv'
        with ledger.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return preflight(tmp_path, ledger)
    return rows, run


def test_approved(dataset):
    assert dataset[1]() == {'videos': 3, 'session_groups': 3}


@pytest.mark.parametrize('field,value,error', [('commercial_approval','unverified','approval'),('permission_record','','approval'),('sha256','bad','checksum'),('session_group','s0','leakage'),('split','train','independent'),('video','../a.mp4','basename')])
def test_reject(dataset, field, value, error):
    rows, run = dataset
    rows[1][field] = value
    with pytest.raises(ValueError, match=error):
        run()


def test_duplicate(dataset):
    rows, run = dataset
    rows[1]['video'] = rows[0]['video']
    rows[1]['sha256'] = rows[0]['sha256']
    with pytest.raises(ValueError, match='duplicate'):
        run()


def test_single_tournament_pilot_is_isolated(tmp_path):
    source = tmp_path / 'one.mp4'
    source.write_bytes(b'clip')
    ledger = tmp_path / 'pilot.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    header = 'video,sha256,session_group,split,commercial_approval,permission_record\n'
    row = f'one.mp4,{digest},event1,train,approved,permission-1\n'
    ledger.write_text(header + row)
    with pytest.raises(ValueError, match='independent'):
        preflight(tmp_path, ledger)
    assert preflight(tmp_path, ledger, pilot=True) == {'videos': 1, 'session_groups': 1}
    for change, error in [('test', 'Pilot'), ('val', 'Pilot')]:
        ledger.write_text(header + row.replace('train', change))
        with pytest.raises(ValueError, match=error):
            preflight(tmp_path, ledger, pilot=True)
    ledger.write_text(header + row.replace('approved', 'pending'))
    with pytest.raises(ValueError, match='approval'):
        preflight(tmp_path, ledger, pilot=True)
