"""Camera-plane game replay. World depth is optional and for rendering only."""
from collections import defaultdict
import numpy as np
from ttanalytics.table import TableCalibration
from ttanalytics.video import iter_frames


def layout(cal):
    # Project through the table homography, including the net and target zones.
    def at(u,v):
        return cal.to_image(np.array([[274*u,152.5*v]]))[0].astype(float).tolist()
    return dict(corners=cal.image_corners.tolist(),net=[at(.5,0),at(.5,1)],
                middle=[at(0,.5),at(1,.5)],
                targets={side:[at(x,y) for x in depths for y in (.18,.5,.82)]
                         for side,depths in [('near',(.65,.9)),('far',(.35,.1))]})


def visible_pose(p):
    xy=np.asarray(p.keypoints,float)
    ok=(np.asarray(p.scores)>=.45)&np.isfinite(xy).all(axis=1)
    if not ok[[5,6,11,12]].all():
        return None
    hip=xy[11:13].mean(0)
    size=float(np.linalg.norm(xy[5:7].mean(0)-hip))
    if not 10<=size<=1500:
        return None
    return dict(t=round(p.t,5),frame=p.frame,hip=hip.tolist(),size=size,
                xy=[q.tolist() if good else None for q,good in zip(xy,ok)])


def attach_world(estimator, image, row, reach=1.58):
    """Extract a single player in stabilized space. Reject unmatched crop subjects."""
    import cv2
    import mediapipe as mp
    from .pose3d import avatar_hints, convert_world_landmarks, upright
    x,y=row['hip']
    size=row['size']
    h,w=image.shape[:2]
    x0,y0=max(0,round(x-reach*size)),max(0,round(y-2.1*size))
    x1,y1=min(w,round(x+reach*size)),min(h,round(y+2*size))
    if x1<=x0 or y1<=y0:
        return
    crop=image[y0:y1,x0:x1]
    prediction=estimator.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)))
    matches=[]
    for landmarks,world in zip(prediction.pose_landmarks,prediction.pose_world_landmarks):
        joints=convert_world_landmarks(world,landmarks)
        if not upright(joints):
            continue
        def middle(i):
            return np.mean([[x0+landmarks[k].x*(x1-x0),y0+landmarks[k].y*(y1-y0)]
                            for k in (i,i+1)],axis=0)
        if (np.linalg.norm(middle(23)-row['hip'])<=.42*size and
                np.linalg.norm(middle(11)-np.mean(row['xy'][5:7],axis=0))<=.45*size):
            matches.append((world,joints))
    if len(matches)!=1:
        return
    world,joints=matches[0]
    origin=np.mean(joints[11:13],axis=0)
    span=np.linalg.norm(np.mean(joints[5:7],axis=0)[:2]-origin[:2])
    if not .22<span<.75:
        return
    # Retain the original measured image-plane joint locations for placement.
    # Do not feed display geometry back into shot or technique analysis.
    row['scale']=float(size/span)
    for k,point in enumerate(row['xy']):
        if point is not None and joints[k] is not None:
            offset=(np.array(point)-row['hip'])/row['scale']
            if np.linalg.norm(offset-joints[k][:2])<.24:
                joints[k][:2]=offset.tolist()
    row['joints']=joints
    row['avatar']=avatar_hints(world,joints)


def game_report(source,result,opts,task=None):
    info=result.info
    cal=TableCalibration.from_string(opts.corners)
    fps=info.fps or 30
    players={'near':[],'far':[]}
    groups=defaultdict(list)
    for p in result.poses:
        row=visible_pose(p)
        if row is not None:
            players[p.player].append(row)
            groups[p.frame].append(row)
    if not all(players.values()):
        return None
    torso=float(np.median([row['size'] for rows in players.values() for row in rows]))
    report=dict(**layout(cal),players=players,torso=torso,start=round(opts.start_s*fps)/fps,
                fps=fps,width=info.width,height=info.height,frames=result.frames_processed)
    if opts.stabilize:
        report['maps']={str(int(i)-round(opts.start_s*fps)):H.tolist()
                        for i,H in result.homographies.items()
                        if H is not None and np.isfinite(H).all()}
    if task and opts.max_s<=12:
        try:
            import cv2
            import mediapipe as mp
            config=mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=task),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,num_poses=2)
            with mp.tasks.vision.PoseLandmarker.create_from_options(config) as estimator:
                for idx,_,image in iter_frames(source,opts.start_s,opts.max_s):
                    if idx not in groups:
                        continue
                    if opts.stabilize:
                        H=result.homographies.get(idx)
                        if H is None:
                            continue
                        image=cv2.warpPerspective(image,H,(info.width,info.height))
                    for row in groups[idx]:
                        attach_world(estimator,image,row)
                        if 'joints' not in row:
                            attach_world(estimator,image,row,1.08)
        except Exception:
            import logging
            logging.exception('Optional per-player depth unavailable')
            report['depth_error']=True
    return report
