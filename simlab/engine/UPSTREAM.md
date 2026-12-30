# Original TT Analytics integration
Upstream kpraneethin007/tt-analytics commit 0be7d26d149e85cb91da39a904f3474e1338e483 reviewed against RallySense 1bc1170f55cdf4f04c3d93bdfba1f0627f91fcc0.
synthetic.py, table.py, events.py, pose.py are identical. ball.py, camera.py and learned.py differ; preserve local modifications pending detailed review.
legacy_adapter reuses original gravity-only inverse launch, camera projection and synthetic rally generation. Legacy coordinates are cm from near-left table surface; SimLab coordinates are metres from net-centred floor. Legacy bounce positions describe table plane, not ball centre. The adapter is a baseline, not a calibrated drag/spin model. Requires vendored ttanalytics on PYTHONPATH. No production integration or deployment in this commit.
