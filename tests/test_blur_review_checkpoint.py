import copy
import pytest
from scripts.blur_review_checkpoint import summarize


def sample():
    return {'inventory': [{'clip': 1, 'sha256': 'a', 'decoded_frames': 4, 'width': 100, 'height': 100}],
            'annotations': [{'clip': 1, 'sha256': 'a', 'frame': 0, 'status': 'visible_blur', 'endpoints': [[1, 2], [3, 4]]},
                            {'clip': 1, 'sha256': 'a', 'frame': 1, 'status': 'unknown'}]}


def test_unknown_not_negative():
    assert summarize(sample()) == {'clips': 1, 'reviewed': 2, 'visible_blur': 1, 'unknown': 1, 'absent': 0, 'occluded': 0}


@pytest.mark.parametrize('mutation', ['duplicate', 'outside', 'unknown_endpoint', 'undecoded', 'hash'])
def test_invalid_review(mutation):
    d = sample()
    if mutation == 'duplicate':
        d['annotations'].append(copy.deepcopy(d['annotations'][0]))
    elif mutation == 'outside':
        d['annotations'][0]['endpoints'][0] = [100, 2]
    elif mutation == 'unknown_endpoint':
        d['annotations'][1]['endpoints'] = [[0, 0], [0, 0]]
    elif mutation == 'undecoded':
        d['annotations'][0]['frame'] = 4
    else:
        d['annotations'][0]['sha256'] = 'other'
    with pytest.raises(ValueError):
        summarize(d)
