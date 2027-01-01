"""Validate incremental review checkpoint without promoting unresolved samples."""
import math


def summarize(checkpoint):
    inventory = checkpoint['inventory']
    clips = {r['clip']: r for r in inventory}
    if len(clips) != len(inventory):
        raise ValueError('duplicate clip identifiers')
    seen = set()
    counts = {'visible_blur': 0, 'unknown': 0, 'absent': 0, 'occluded': 0}
    for row in checkpoint['annotations']:
        clip = clips[row['clip']]
        key = (clip['sha256'], row['frame'])
        if row['sha256'] != clip['sha256'] or key in seen:
            raise ValueError('invalid source or duplicate frame')
        seen.add(key)
        if not isinstance(row['frame'], int) or not 0 <= row['frame'] < (clip['decoded_frames'] or 0):
            raise ValueError('frame not decoded')
        state = row['status']
        if state not in counts:
            raise ValueError('invalid status')
        if state == 'visible_blur':
            points = row['endpoints']
            if len(points) != 2 or any(len(p) != 2 for p in points):
                raise ValueError('expected two endpoints')
            w, h = clip.get('review_width', clip['width']), clip.get('review_height', clip['height'])
            if not all(math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h for x, y in points):
                raise ValueError('endpoint outside reviewed raster')
        elif 'endpoints' in row:
            raise ValueError('nonvisible frame cannot contain endpoints')
        counts[state] += 1
    return {'clips': len(clips), 'reviewed': len(seen), **counts}
