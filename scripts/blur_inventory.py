"""Verify private checkpoint, scan display-oriented frames and flag potential overlaps."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from .blur_review_checkpoint import summarize


def overlaps(signatures, threshold=.92):
    """Five consecutive similar seconds at any offset. Static cameras can false-match."""
    matches=[]
    for i,a in signatures.items():
        for j,b in signatures.items():
            if j<=i:
                continue
            matrix=a@b.T
            best=None
            for offset in range(5-len(a),len(b)-4):
                corr=np.diagonal(matrix,offset)
                scores=np.convolve(corr,np.ones(5)/5,'valid')
                score=float(scores.max())
                if score>=threshold and (best is None or score>best[0]):
                    best=(score,offset)
            if best:
                matches.append(dict(clips=[i,j],similarity=best[0],offset_seconds=best[1]))
    return matches


def audit(source, root, dest):
    if dest.exists():
        raise FileExistsError('Choose a new private checkpoint')
    data=json.loads(source.read_text())
    summarize(data)
    signatures={}
    seen={}
    for row in data['inventory']:
        path=(root/row['video']).resolve()
        if path.parent!=root.resolve():
            raise ValueError('Unsafe video path')
        with path.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=row['sha256'] or path.stat().st_size!=row['bytes']:
            raise ValueError('Source mismatch')
        if digest in seen:
            row['duplicate_of']=seen[digest]
        seen[digest]=row['clip']
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
             '-show_entries','stream_side_data=rotation','-of','json',str(path)]))
        row['rotation']=next((s['rotation'] for s in meta['streams'][0].get('side_data_list',[])
                              if 'rotation' in s),0)
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        fps=cap.get(5)
        frames=[]
        n=0
        try:
            while cap.grab():
                if n==round(len(frames)*fps):
                    ok,img=cap.retrieve()
                    if not ok:
                        raise ValueError('Cannot read selected frame')
                    row['display_shape']=list(img.shape[:2])
                    small=cv2.resize(img,(32,18),interpolation=cv2.INTER_AREA)
                    vec=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).flatten().astype(np.float32)
                    vec-=vec.mean()
                    frames.append(vec/max(1.,np.linalg.norm(vec)))
                n+=1
        finally:
            cap.release()
        if not n or fps<=0:
            raise ValueError('Decode failed')
        row['decoded_frames']=n
        signatures[row['clip']]=np.stack(frames)
        print(row['clip'],n,flush=True)
    data.update(exact_unique_sha256=len(seen),sequentially_decoded_clips=len(signatures),
                sequentially_decoded_frames=sum(r['decoded_frames'] for r in data['inventory']),
                overlap_candidates=overlaps(signatures))
    summarize(data)
    dest.write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['checkpoint','root','dest']:
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    audit(a.checkpoint,a.root,a.dest)
