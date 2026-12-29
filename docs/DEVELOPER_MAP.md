# RallySense developer map

## Request flow
Browser app.js -> routes_jobs.py -> jobs.py -> job_worker.py -> analysis_service.py -> vendored analytics -> report.js.

## Modules
- app/config.py: paths, version, limits.
- app/main.py: FastAPI assembly and health.
- app/routes_jobs.py: HTTP job and output endpoints.
- app/routes_calibration.py: server preview fallback.
- app/table_detection.py: automatic calibration.
- app/jobs.py: queue, worker lifetime, cancellation, timeout.
- app/job_worker.py: warm process and state updates.
- app/analysis_service.py: orchestration and result payload.
- app/static/app.js: upload and job polling.
- app/static/report.js: charts and results.
- app/static/calibration.js: video preview and corner selection.
- vendor/ttanalytics/src/ttanalytics/: ball, learned model, pose, camera, events, table, video and analysis.

## Debugging
Start with GET /api/health; confirm version. Follow the job ID in Render logs and GET /api/jobs/{id}. Check calibration before tuning tracking. Compare annotated preview with ground truth; never treat interpolated points as detections. Run pytest before deployment. Job state is ephemeral on Render without persistent storage.

## Known limitations
120-second clip cap, 100 MiB upload cap, sampled pose overlay, experimental fast rally mode. Full match segmentation and live streaming are not implemented.
