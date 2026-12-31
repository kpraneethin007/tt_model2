"""Process bounded windows in a common calibration reference."""
from dataclasses import replace
from ttanalytics.analyze import analyze
from ttanalytics.events import build_rallies
from ttanalytics.table import TableCalibration

def windows(start,duration,chunk=30):
    offset=0.
    while offset<duration-1e-6:
        length=min(chunk,duration-offset)
        yield start+offset,length
        offset+=length

def analyze_segments(source,opts,info):
    duration=min(opts.max_s or info.duration_s,max(0,info.duration_s-opts.start_s))
    if duration<=0: raise ValueError("Start beyond video end")
    merged=None
    for start,length in windows(opts.start_s,duration):
        def progress(stage,pct):
            if opts.progress:
                opts.progress(stage+" (segment)",min(80,int(10+70*((start-opts.start_s)+length*max(0,pct-10)/70)/duration)))
        part=analyze(source,replace(opts,start_s=start,max_s=length,corners_at_s=opts.start_s,progress=progress))
        if merged is None: merged=part
        else:
            merged.frames_processed+=part.frames_processed
            merged.elapsed_s+=part.elapsed_s
            merged.ball.extend(part.ball)
            merged.poses.extend(part.poses)
            merged.homographies.update(part.homographies)
    merged.rallies=[] if opts.pose_only else build_rallies(merged.ball,TableCalibration.from_string(opts.corners),info.fps or 30)
    return merged
