"""使い方: uv run app.py 動画.mp4 [--port 8765]"""
import argparse
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import pipeline as pl

ROOT = Path(__file__).parent
app = FastAPI()
video: Path
store: Path
project = {"image": [], "court": [], "result": None}
job = {"running": False, "progress": 0.0, "error": None}
lock = threading.Lock()


class Calibration(BaseModel):
    image: list[tuple[float, float]]
    court: list[tuple[float, float]]


class Analysis(BaseModel):
    detector: str = "rfdetr"


class Team(BaseModel):
    id: int
    team: int  # 0, 1 = チーム / -1 = 除外


def save():
    store.parent.mkdir(exist_ok=True)
    tmp = store.with_suffix(".tmp")
    tmp.write_text(json.dumps(project))
    tmp.replace(store)


def calibration():
    if len(project["image"]) < 4:
        return None
    H, error = pl.fit_homography(project["image"], project["court"])
    return {"error": error, "inverse": np.linalg.inv(H).tolist()}


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/video")
def get_video():
    return FileResponse(video)


@app.get("/api/state")
def state():
    return {**project, "name": video.name, "landmarks": pl.LANDMARKS, "calibration": calibration(), "job": job}


@app.get("/api/job")
def get_job():
    return job


@app.post("/api/calibrate")
def calibrate(c: Calibration):
    with lock:
        if job["running"]:
            raise HTTPException(409, "解析中は変更できません")
        try:
            pl.fit_homography(c.image, c.court)
        except ValueError as e:
            raise HTTPException(400, str(e))
        project.update(image=c.image, court=c.court, result=None)  # 位置が変わるので古い結果は捨てる
        save()
    return calibration()


@app.post("/api/analyze")
def analyze(a: Analysis):
    if a.detector not in pl.DETECTORS:
        raise HTTPException(400, "不明な検出器です")
    with lock:
        if job["running"]:
            raise HTTPException(409, "すでに解析中です")
        if len(project["image"]) < 4:
            raise HTTPException(400, "先に位置合わせをしてください")
        H, _ = pl.fit_homography(project["image"], project["court"])
        job.update(running=True, progress=0.0, error=None)

    def run():
        try:
            project["result"] = pl.analyze(str(video), H, a.detector, progress=lambda p: job.update(progress=p))
            save()
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            job["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return job


@app.post("/api/team")
def set_team(t: Team):
    with lock:
        for k in (project["result"] or {}).get("tracks", []):
            if k["id"] == t.id and t.team in (-1, 0, 1):
                k["team"] = t.team
                save()
                return k
    raise HTTPException(404, "軌跡がありません")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    video = args.video.resolve()
    if not video.is_file():
        ap.error(f"動画がありません: {video}")
    key = hashlib.sha1(f"{video}:{video.stat().st_size}".encode()).hexdigest()[:10]
    store = ROOT / "data" / f"{video.stem}-{key}.json"
    if store.exists():
        project.update(json.loads(store.read_text()))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
