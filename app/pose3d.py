"""Optional offline estimated 3D pose exporter, with no guessed depth fallback.

Usage: python -m app.pose3d VIDEO MODEL.task OUTPUT.json
Requires MediaPipe Tasks and a separately acquired Pose Landmarker model.
Use a cropped, single-player clip. Does not track identities across multiple people.
"""
import argparse
import json
import math
from pathlib import Path

# COCO order used by the existing viewer, mapped to MediaPipe's 33 landmarks.
COCO_TO_MP=(0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28)

def convert_world_landmarks(world, image, threshold=.5):
    """Confidence gate model-estimated XYZ; unavailable joints remain null."""
    if len(world)!=33 or len(image)!=33:
        return None
    joints=[]
    for i in COCO_TO_MP:
        w,p=world[i],image[i]
        xyz=[float(w.x),float(w.y),float(w.z)]
        quality=[getattr(p,"visibility",None),getattr(p,"presence",None)]
        if not all(v is not None and math.isfinite(v) and v>=threshold for v in quality) or not all(map(math.isfinite,xyz)):
            joints.append(None)
        else:
            joints.append(xyz)
    if any(joints[i] is None for i in (5,6,11,12)):
        return None
    return joints

def avatar_hints(world, joints):
    """Separate display-only predictions. Never substitute these in measurement joints."""
    hints = {}
    for k, idx in list(enumerate(COCO_TO_MP)) + [
            ('leftToe',31),('rightToe',32),('leftIndex',19),('rightIndex',20)]:
        if isinstance(k,int) and (joints[k] is not None):
            continue
        w = world[idx]
        xyz = [float(w.x),float(w.y),float(w.z)]
        if all(math.isfinite(v) and abs(v)<3 for v in xyz):
            hints[str(k)] = xyz
    return hints


def upright(joints):
    """Reject inverted torso estimates in upright table tennis recordings."""
    return joints is not None and joints[5][1]+joints[6][1] < joints[11][1]+joints[12][1]


def estimate_frame(estimator, frame):
    import cv2
    import mediapipe as mp
    # A second crop context can rescue truncated detections on close-up footage.
    # Never select between multiple players or reflect an inverted body.
    pad = round(min(frame.shape[:2]) * .185)
    candidate = None
    for border in (0, pad):
        view = cv2.copyMakeBorder(frame, border, border, border, border,
                                  cv2.BORDER_CONSTANT) if border else frame
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        prediction = estimator.detect(image)
        if len(prediction.pose_world_landmarks)>1 or len(prediction.pose_landmarks)>1:
            return None
        if not prediction.pose_world_landmarks or not prediction.pose_landmarks:
            continue
        world = prediction.pose_world_landmarks[0]
        joints = convert_world_landmarks(world, prediction.pose_landmarks[0])
        if upright(joints):
            pose = dict(joints=joints, avatar=avatar_hints(world,joints), padded=bool(border))
            # Prefer a crop that resolves both ankles below the hip line.
            if all(joints[k] and joints[k][1] > .35 for k in (15,16)):
                return pose
            if candidate is None:
                candidate = pose
    return candidate


def export(video, model, output, sample_fps=10, max_seconds=60, start_seconds=0):
    import cv2
    import mediapipe as mp
    from ttanalytics.video import probe
    if not Path(model).is_file():
        raise ValueError("A local Pose Landmarker .task model is required")
    if not (0<sample_fps<=30 and 0<max_seconds<=60 and 0<=start_seconds and math.isfinite(start_seconds)):
        raise ValueError("Invalid sampling rate or clip duration")
    info=probe(video)
    cap=cv2.VideoCapture(str(video))
    frames=[]
    try:
        fps=info.fps
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0:
            raise ValueError("Cannot read video with valid frame rate")
        opts=mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=2,
            min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
        with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as estimator:
            stride=max(1,math.ceil(fps/sample_fps))
            i=0
            while i/fps<start_seconds+max_seconds:
                ok,frame=cap.read()
                if not ok: break
                if i/fps>=start_seconds and i%stride==0:
                    t=i/fps
                    pose = estimate_frame(estimator, frame)
                    if pose:
                        frames.append(dict(t=t, **pose))
                i+=1
    finally:
        cap.release()
    data={"schema":"rallysense-world-pose-v1","source":"MediaPipe Pose Landmarker world landmarks",
          "dimension":"model-estimated 3D, hip-relative","units":"model-estimated meters, not calibrated",
          "reference_status":"unreviewed","frames":frames,
          "limitations":"Single visible player only. Depth is inferred by the model; no measured 3D accuracy or racket contact."}
    Path(output).write_text(json.dumps(data,allow_nan=False))
    return data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video");parser.add_argument("model");parser.add_argument("output")
    parser.add_argument("--fps",type=float,default=10)
    parser.add_argument("--max-seconds",type=float,default=60)
    args=parser.parse_args()
    result=export(args.video,args.model,args.output,args.fps,args.max_seconds)
    print(f"Exported {len(result['frames'])} estimated 3D pose samples")
if __name__=="__main__":
    main()
