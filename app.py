"""使い方: uv run app.py 動画.mp4 [--port 8765]"""
import argparse
import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import ball
import edits
import flight
import pipeline as pl
import tactics

ROOT = Path(__file__).parent
app = FastAPI()
video: Path
store: Path
project = {"image": [], "court": [], "half": False, "result": None}
job = {"running": False, "progress": 0.0, "error": None}
history = []  # 元に戻す用。起動中だけ保持する
lock = threading.Lock()


class Calibration(BaseModel):
    image: list[tuple[float, float]]
    court: list[tuple[float, float]]
    half: bool = False  # 3x3のハーフコート


class Analysis(BaseModel):
    detector: str = "rfdetr"


class Edit(BaseModel):
    op: Literal["merge", "split", "swap", "update", "shot", "undo"]
    id: int = 0
    other: int = 0
    t: float = 0
    name: str | None = None
    team: int | None = None  # 0, 1 = チーム / -1 = 除外
    mark: Literal["made", "miss", "none"] | None = None  # none = シュートではない


def save():
    store.parent.mkdir(exist_ok=True)
    tmp = store.with_suffix(".tmp")
    tmp.write_text(json.dumps(project))
    tmp.replace(store)


def calibration():
    if len(project["image"]) < 4:
        return None
    H, error = pl.fit_homography(project["image"], project["court"])
    return {"error": error, "inverse": np.linalg.inv(H).tolist(), "hoops": pl.hoops(H, video_size(), project["half"])}


@lru_cache
def video_size():
    cap = cv2.VideoCapture(str(video))
    return cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)


def derived():
    """保持・パス・シュート・スクリーン・スタッツは保存せず、手で直した後の軌跡から毎回求める。"""
    result = project["result"]
    if not result:
        return {"possession": None, "shots": [], "screens": [], "attacks": [], "links": [], "stats": None}
    marks = result.get("marks", {})
    # 人が「シュートではない」とした飛球は、パスとして扱う
    flights = [{**f, "hoop": None} if marks.get(str(f["start"])) == "none" else f for f in result.get("flights", [])]
    found = ball.possession(result.get("ball", []), result["tracks"], flights)
    shooters = found.pop("shooters")
    shots = flight.shots(flights, result["tracks"], marks, pl.HOOPS, shooters, project["half"])
    screens = tactics.screens(result["tracks"], found["holds"], shots)
    return {"possession": found, "shots": shots, "screens": screens, "attacks": tactics.attacks(result["tracks"], found, shots, screens),
            "links": tactics.links(found["moves"]), "stats": tactics.stats(result["tracks"], found, shots, screens)}


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/video")
def get_video():
    return FileResponse(video)


@app.get("/api/state")
def state():
    return {**project, "name": video.name, "landmarks": pl.LANDMARKS, "half_landmarks": pl.HALF_LANDMARKS, "calibration": calibration(), **derived(), "job": job, "undo": len(history)}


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
        project.update(image=c.image, court=c.court, half=c.half, result=None)  # 位置が変わるので古い結果は捨てる
        history.clear()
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
        half = project["half"]
        job.update(running=True, progress=0.0, error=None)

    def run():
        try:
            result = pl.analyze(str(video), H, a.detector, half, progress=lambda p: job.update(progress=p))
            with lock:
                project["result"] = result
                history.clear()
                save()
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            job["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return job


@app.post("/api/edit")
def edit(e: Edit):
    with lock:
        if job["running"]:
            raise HTTPException(409, "解析中は変更できません")
        result = project["result"]
        if not result:
            raise HTTPException(400, "先に解析してください")
        try:
            if e.op == "undo":
                if not history:
                    raise ValueError("元に戻す操作がありません")
                new = history.pop()
            elif e.op == "shot":
                key = str(e.t)
                if not any(str(f["start"]) == key and f["hoop"] is not None for f in result.get("flights", [])):
                    raise ValueError("シュートがありません")
                marks = {k: m for k, m in result.get("marks", {}).items() if k != key}
                new = {**result, "marks": {**marks, key: e.mark} if e.mark else marks, "edited": True}
            else:
                new = {**result, "edited": True, "tracks": {
                    "merge": lambda k: edits.merge(k, e.id, e.other),
                    "split": lambda k: edits.split(k, e.id, e.t),
                    "swap": lambda k: edits.swap(k, e.id, e.other, e.t),
                    "update": lambda k: edits.update(k, e.id, e.name, e.team),
                }[e.op](result["tracks"])}
            if e.op != "undo":
                history.append(result)
                del history[:-50]
        except ValueError as x:
            raise HTTPException(400, str(x))
        project["result"] = new
        save()
        return {"result": project["result"], **derived(), "undo": len(history)}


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
