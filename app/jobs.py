"""Single warm subprocess; cancel/timeout kills its entire process group."""
import json, os, queue, re, shutil, signal, subprocess, sys, threading, time, uuid
from fastapi import HTTPException
from app.config import MAX_UPLOAD_BYTES, UPLOAD_ERROR, MAX_ANALYSIS_SECONDS

def atomic(path, data):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(data,stream,separators=(",",":"))
    tmp.replace(path)

class JobManager:
    def __init__(self, data, root):
        self.data,self.root=data,root
        self.q=queue.Queue(maxsize=3)
        self.lock=threading.Lock()
        self.proc=None
        self.active=None
        self.cancelled=set()
        self.thread=None

    def status(self, jid):
        if not re.fullmatch(r"[0-9a-f]{32}",jid): raise HTTPException(404,"Job not found")
        p=self.data/jid/"state.json"
        if not p.exists(): raise HTTPException(404,"Job unavailable")
        d=json.loads(p.read_text())
        if d["status"] in ("queued","processing") and not (self.thread and self.thread.is_alive()):
            d={"status":"failed","detail":"Server restarted; please submit again.","job_id":jid}
        return d

    def submit(self, video, options):
        jid=uuid.uuid4().hex
        folder=self.data/jid
        folder.mkdir()
        try:
            with (folder/"upload.bin").open("wb") as f:
                size=0
                while chunk:=video.file.read(1024*1024):
                    size+=len(chunk)
                    if size>MAX_UPLOAD_BYTES: raise HTTPException(413,UPLOAD_ERROR)
                    f.write(chunk)
            if not size: raise HTTPException(400,"Empty video")
            atomic(folder/"request.json",{"filename":video.filename,"options":options})
            atomic(folder/"state.json",{"status":"queued","job_id":jid,"progress":0})
            with self.lock:
                try: self.q.put_nowait(jid)
                except queue.Full: raise HTTPException(429,"Queue full; try later")
                if not self.thread or not self.thread.is_alive():
                    self.thread=threading.Thread(target=self.loop,daemon=True)
                    self.thread.start()
            return {"status":"queued","job_id":jid}
        except Exception:
            shutil.rmtree(folder,ignore_errors=True)
            raise

    def cancel(self,jid):
        with self.lock:
            d=self.status(jid)
            if d["status"] in ("queued","processing"):
                self.cancelled.add(jid)
                return {"status":"cancelling","job_id":jid}
            return d

    def stop_worker(self):
        if self.proc:
            try: os.killpg(self.proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            self.proc.wait()
            self.proc=None

    def loop(self):
        while True:
            jid=self.q.get()
            folder=self.data/jid
            state=folder/"state.json"
            try:
                with self.lock:
                    self.active=jid
                    cancelled=jid in self.cancelled
                if cancelled:
                    atomic(state,{"status":"cancelled","job_id":jid})
                    continue
                atomic(state,{"status":"processing","job_id":jid,"progress":1,"stage":"Starting worker"})
                if not self.proc or self.proc.poll() is not None:
                    self.proc=subprocess.Popen([sys.executable,"-m","app.job_worker"],cwd=self.root,stdin=subprocess.PIPE,text=True,start_new_session=True)
                self.proc.stdin.write(str(folder)+"\n")
                self.proc.stdin.flush()
                duration=json.loads((folder/"request.json").read_text())["options"].get("duration_s") or MAX_ANALYSIS_SECONDS
                timeout=max(600,min(MAX_ANALYSIS_SECONDS,float(duration))*30)
                deadline=time.monotonic()+timeout
                while True:
                    with self.lock: cancelled=jid in self.cancelled
                    if cancelled or time.monotonic()>deadline:
                        self.stop_worker()
                        atomic(state,{"status":"cancelled" if cancelled else "failed","job_id":jid,"detail":"Cancelled" if cancelled else "Analysis exceeded processing timeout"})
                        break
                    d=json.loads(state.read_text())
                    if d["status"] in ("completed","failed"): break
                    if self.proc.poll() is not None: raise RuntimeError("Worker exited; possible memory limit")
                    time.sleep(.5)
            except Exception as exc:
                self.stop_worker()
                atomic(state,{"status":"failed","job_id":jid,"detail":str(exc)})
            finally:
                (folder/"upload.bin").unlink(missing_ok=True)
                with self.lock:
                    self.active=None
                    self.cancelled.discard(jid)
                self.q.task_done()
