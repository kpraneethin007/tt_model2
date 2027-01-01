"""Export wrist crops and masked features from a private technique-mode report."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from app.racket import patch
from app.technique import frame_features
from app.shot_intelligence import validate_manifest


def prepare(video,report,dest,session,player_id,permission,side,split):
    doc=json.loads(report.read_text())
    result=doc.get('result',doc)
    if result['calibration']['mode']!='solo_uncalibrated':
        raise ValueError('Require fixed-camera solo report in the source pixel space')
    dest.mkdir(exist_ok=True,parents=True)
    poses=[SimpleNamespace(**dict(a,keypoints=np.asarray(a['keypoints']),scores=np.asarray(a['scores'])))
           for a in result['poses'] if a['player']==side]
    if not poses:
        raise ValueError('No pose samples')
    info=result['intelligence']
    rackets={(a['player'],a['frame'],a['arm']):a for a in info['rackets']}
    frames=frame_features(poses,rackets,{},info['contacts'],side)
    (dest/'features.json').write_text(json.dumps(frames))
    base=dict(session=session,video=video.name,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
              player=side,player_id=player_id,permission=permission,split=split,hand='unknown',stroke='unknown',
              spin=['unknown'],spin_evidence='unknown',review='pending')
    shots=[dict(base,start_s=s['start'],end_s=s['end'],peak_s=s['t'],features='features.json')
           for s in info['shots'] if s['player']==side]
    index={p.frame:p for p in poses}
    crops=[]
    v=cv2.VideoCapture(str(video))
    fps=v.get(5)
    try:
        for i in range(max(index)+1):
            if not v.grab():
                raise ValueError('Truncated input')
            if i not in index:
                continue
            ok,f=v.retrieve()
            if not ok:
                raise ValueError('Cannot decode frame')
            p=index[i]
            for arm,w,s,h in [('left',9,5,11),('right',10,6,12)]:
                if not np.all(p.scores[[w,s,h]]>=.5):
                    continue
                extent=np.linalg.norm(p.keypoints[s]-p.keypoints[h])*1.25
                if extent<40:
                    continue
                name=f'{i}-{arm}.png'
                if not cv2.imwrite(str(dest/name),patch(f,p.keypoints[w],extent)):
                    raise IOError('Unable to save crop')
                crops.append(dict(base,crop=name,start_s=p.t,end_s=p.t+1/fps,arm=arm,frame=i,
                                  visibility='unknown',wrist=p.keypoints[w].tolist(),extent=float(extent)))
    finally:
        v.release()
    for name,rows in [('shots',shots),('crops',crops)]:
        validate_manifest(rows)
        (dest/(name+'.json')).write_text(json.dumps(rows,indent=2))
        print(name,len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('video','report','dest'):
        p.add_argument(arg,type=Path)
    for arg in ('session','player_id','permission'):
        p.add_argument(arg)
    p.add_argument('--side',default='near')
    p.add_argument('--split',choices=['train','val','test'],default='train')
    prepare(**vars(p.parse_args()))
