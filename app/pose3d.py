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
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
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
                    image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                    prediction=estimator.detect_for_video(image,round(t*1000))
                    # Refuse ambiguous multi-person frames rather than switching identity.
                    if len(prediction.pose_world_landmarks)==1 and len(prediction.pose_landmarks)==1:
                        joints=convert_world_landmarks(prediction.pose_world_landmarks[0],prediction.pose_landmarks[0])
                        if joints is not None: frames.append({"t":t,"joints":joints})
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
