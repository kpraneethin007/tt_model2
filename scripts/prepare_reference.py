"""Prepare an unapproved private reference packet from a single selected movement."""
import argparse
import json
from pathlib import Path
from app.personal import window, world_reference


def prepare(result, index):
    report = result['intelligence']
    if not 0 <= index < len(report['shots']):
        raise ValueError('Choose an existing movement index.')
    shot = report['shots'][index]
    if shot['view'] not in ('side', 'rear', 'diagonal', 'overhead'):
        raise ValueError('The recording must have a known view.')
    frames = [dict(t=f['t'], joints=f['joints']) for f in shot['motion']]
    if window(frames, shot['arm']) is None:
        raise ValueError('Insufficient continuous observations for a reference.')
    # Reviewers must supply the technique, applicable conditions, and evidence.
    packet = dict(approval='pending', rights='pending', permission_id=None,
                  coach=None, review_id=None, source=None, reference_animation=None,
                  view=shot['view'], arm=shot['arm'], frames=frames,
                  stroke=None, hand=None, level=None, grip=None, style=None, feed=None,
                  metric=None, range=None, direction=None, max_distance=None,
                  correction=None, why=None, drill=None)
    world = result.get('world')
    if world and result['calibration']['mode']=='solo_uncalibrated':
        clip = [f for f in world['frames'] if shot['start'] <= f['t'] <= shot['end']]
        aligned = world_reference(dict(packet, world=dict(schema=world['schema'],frames=clip)))
        if aligned:
            packet['world'] = aligned
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result',type=Path)
    parser.add_argument('index',type=int)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    raw = json.loads(args.result.read_text())
    packet = prepare(raw.get('result', raw),args.index)
    with args.output.open('x') as out:
        json.dump(packet,out,allow_nan=False,indent=2)


if __name__ == '__main__':
    main()
