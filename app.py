"""使い方: uv run app.py 動画.mp4 [--port 8765] / 撮影しながら使うとき: uv run app.py --live"""
import argparse
import hashlib
import json
import secrets
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

import edits
import live
import pipeline as pl
import reel
import report

ROOT = Path(__file__).parent
app = FastAPI()
video: Path | None = None  # 撮影を始めるまでは None
store: Path | None = None
filming = False  # --live で起動した
password = None  # 他の端末からも開けるようにしたときだけ使う
project = {"image": [], "court": [], "half": False, "result": None}
job = {"running": False, "live": False, "progress": 0.0, "error": None, "updates": 0, "until": 0.0}
latest = None  # 撮影中の (結果, スタッツなど)
memo = None  # 最後に求めた (結果, ハーフコートか, スタッツなど)
source = None  # 撮影中の録画
detector = None  # 準備中の検出器
history = []  # 元に戻す用。起動中だけ保持する
lock = threading.Lock()
cutting = threading.Lock()  # 動画の書き出しは1つずつ


class Calibration(BaseModel):
    image: list[tuple[float, float]]
    court: list[tuple[float, float]]
    half: bool = False  # 3x3のハーフコート
    size: tuple[int, int] | None = None  # 撮影前だけ。カメラの映像の大きさ


class Analysis(BaseModel):
    detector: str = "rfdetr"


class Edit(BaseModel):
    op: Literal["merge", "split", "swap", "update", "shot", "play", "type", "period", "hide", "undo"]
    id: int = 0
    other: int = 0
    t: float = 0
    name: str | None = None
    team: int | None = None  # 0, 1 = チーム / -1 = 除外
    mark: Literal["made", "miss", "none"] | None = None  # none = シュートではない
    kind: Literal["screen", "lapse"] | None = None  # hide のとき、どの候補か


class Reel(BaseModel):
    clips: list[tuple[float, float]]


def store_for(video):
    key = hashlib.sha1(f"{video}:{video.stat().st_size}".encode()).hexdigest()[:10]
    return ROOT / "data" / f"{video.stem}-{key}.json"


def save():
    if store is None:
        return
    store.parent.mkdir(exist_ok=True)
    tmp = store.with_suffix(".tmp")
    tmp.write_text(json.dumps(project))
    tmp.replace(store)


def calibration():
    if len(project["image"]) < 4:
        return None
    H, error = pl.fit_homography(project["image"], project["court"])
    return {"error": error, "inverse": np.linalg.inv(H).tolist(), "hoops": pl.hoops(H, video_size(), project["half"])}


def video_size():
    if project.get("size"):
        return tuple(project["size"])
    cap = cv2.VideoCapture(str(video))
    return cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)


def derived():
    result = project["result"]
    # 撮影中の分は、集計と一緒に別のプロセスで求めてある
    global memo
    if latest and latest[0] is result:
        return latest[1]
    # 修正のたびに結果は新しく作られるので、同じものなら計算し直さない
    if memo is None or memo[0] is not result or memo[1] != project["half"]:
        memo = result, project["half"], pl.derive(result, project["half"])
    return memo[2]


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/video")
def get_video():
    if video is None:
        raise HTTPException(404, "まだ撮影していません")
    return FileResponse(video)


@app.get("/api/state")
def state():
    return {**project, "name": video.name if video else "撮影の準備", "video": video is not None and not job["live"], "filming": filming, "kinds": report.KINDS, "landmarks": pl.LANDMARKS, "half_landmarks": pl.HALF_LANDMARKS, "calibration": calibration(), **derived(), "job": job, "undo": len(history)}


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
        if video is None and not c.size:
            raise HTTPException(400, "先にカメラを開いてください")
        project.update(image=c.image, court=c.court, half=c.half, result=None)  # 位置が変わるので古い結果は捨てる
        if c.size:
            project["size"] = c.size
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
        if video is None:
            raise HTTPException(400, "先に撮影してください")
        if len(project["image"]) < 4:
            raise HTTPException(400, "先に位置合わせをしてください")
        H, _ = pl.fit_homography(project["image"], project["court"])
        old = project["result"] or {}
        half, before = project["half"], old.get("tracks", [])
        job.update(running=True, progress=0.0, error=None)

    def run():
        try:
            result = pl.analyze(str(video), H, a.detector, half, progress=lambda p: job.update(progress=p))
            result["tracks"] = pl.keep_teams(result["tracks"], before)
            if old.get("periods"):  # 映像の時刻なので、軌跡が変わってもそのまま使える
                result["periods"] = old["periods"]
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


@app.post("/api/live/start")
def start(kind: Literal["mp4", "webm"]):
    global video, store, source
    with lock:
        if not filming:
            raise HTTPException(400, "撮影するには --live を付けて起動してください")
        if job["running"]:
            raise HTTPException(409, "すでに解析中です")
        if len(project["image"]) < 4 or not project.get("size"):
            raise HTTPException(400, "先に位置合わせをしてください")
        H, _ = pl.fit_homography(project["image"], project["court"])
        half, size = project["half"], project["size"]
        folder = ROOT / "recordings"
        folder.mkdir(exist_ok=True)
        video = folder / f"{time.strftime('%Y%m%d-%H%M%S')}.{kind}"
        store = None  # 録画の大きさが決まる、撮影の終わりに保存する
        source = live.Growing(video)
        project["result"] = None
        history.clear()
        job.update(running=True, live=True, progress=0.0, error=None, updates=0, until=0.0)

    def publish(result, found, until):
        global latest
        with lock:
            latest = result, found
            project["result"] = result
            job.update(updates=job["updates"] + 1, until=until)

    def run():
        global store
        try:
            live.follow(source, H, half, size, publish, detector.result())
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            source.finish()
            with lock:
                store = store_for(video)
                save()
            job.update(running=False, live=False)

    threading.Thread(target=run, daemon=True).start()
    return job


@app.post("/api/live/chunk")
async def chunk(n: int, request: Request):
    if request.headers.get("content-type") != "application/octet-stream":  # 他のサイトのページからは送れない形式に限る
        raise HTTPException(415, "録画の形式が違います")
    data = await request.body()
    try:
        if source is None:
            raise ValueError("撮影を始めていません")
        source.push(n, data)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return job


@app.post("/api/live/stop")
def stop():
    if source is None:
        raise HTTPException(409, "撮影を始めていません")
    source.finish()
    return job


@app.middleware("http")
async def guard(request: Request, call_next):
    """同じWi-Fiの他の人に見られないよう、起動時に表示したURLを開いた端末だけを通す。"""
    if password:
        same = lambda given: secrets.compare_digest((given or "").encode(), password.encode())
        if same(request.query_params.get("key")):
            r = RedirectResponse("/")
            r.set_cookie("key", password, httponly=True, samesite="strict", secure=request.url.scheme == "https", max_age=86400)
            return r
        if not same(request.cookies.get("key")):
            return PlainTextResponse("起動時に表示されたURLを開いてください", 403)
    return await call_next(request)


@app.get("/api/similar")
def similar(t: float):
    result = project["result"]
    if not result:
        raise HTTPException(400, "先に解析してください")
    found = derived()
    try:
        return pl.scout.alike(t, result["tracks"], found["shots"], found["attacks"], pl.HOOPS, project["half"])
    except ValueError as x:
        raise HTTPException(400, str(x))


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
            elif e.op == "play":
                attack = next((a for a in derived()["attacks"] if a["t"] - .01 <= e.t <= a["end"] + .01), None)
                if not attack:
                    raise ValueError("攻撃がありません")
                name = (e.name or "").strip()[:20]
                rest = [p for p in result.get("plays", []) if not attack["t"] <= p["t"] <= attack["end"]]
                new = {**result, "plays": rest + [{"t": round((attack["t"] + attack["end"]) / 2, 3), "name": name}] * bool(name), "edited": True}
            elif e.op == "type":
                attack = next((a for a in derived()["attacks"] if a["t"] - .01 <= e.t <= a["end"] + .01), None)
                if not attack:
                    raise ValueError("攻撃がありません")
                if e.name and e.name not in report.KINDS:
                    raise ValueError("攻撃の種類がありません")
                rest = [p for p in result.get("types", []) if not attack["t"] <= p["t"] <= attack["end"]]
                new = {**result, "types": rest + [{"t": round((attack["t"] + attack["end"]) / 2, 3), "type": e.name}] * bool(e.name), "edited": True}
            elif e.op == "period":
                if e.t <= 0:
                    raise ValueError("最初のピリオドは、映像の始まりからです")
                new = {**result, "periods": report.periods(result.get("periods", []), e.t)}
            elif e.op == "hide":
                if not e.kind:
                    raise ValueError("候補の種類がありません")
                hidden = result.get("hidden", {})
                new = {**result, "hidden": {**hidden, e.kind: [*hidden.get(e.kind, []), e.t]}, "edited": True}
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


@app.post("/api/reel")
def make_reel(r: Reel):
    """選んだ場面をつないだ動画"""
    if video is None or job["live"]:
        raise HTTPException(409, "撮影を終えてから書き出してください")
    if not 1 <= len(r.clips) <= 300 or any(not 0 <= a < b <= a + 120 for a, b in r.clips):
        raise HTTPException(400, "場面の選び方が正しくありません")
    if not cutting.acquire(blocking=False):
        raise HTTPException(409, "別の動画を書き出しています")
    out = Path(tempfile.mkstemp(suffix=".mp4")[1])
    try:
        reel.cut(video, r.clips, out)
    except Exception as x:
        out.unlink(missing_ok=True)
        raise HTTPException(400, str(x) if isinstance(x, ValueError) else f"書き出せませんでした: {type(x).__name__}")
    finally:
        cutting.release()
    return FileResponse(out, media_type="video/mp4", background=BackgroundTask(out.unlink, missing_ok=True))


def address():
    """他の端末から見た、このパソコンのアドレス。通信はしない(UDPの宛先を決めるだけ)。"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument("--live", action="store_true", help="ブラウザーのカメラで撮影しながら解析する")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--share", action="store_true", help="同じWi-Fiの端末からも開けるようにする")
    ap.add_argument("--cert", type=Path, help="HTTPSの証明書。他の端末のカメラを使うには必要")
    ap.add_argument("--key", type=Path, help="証明書の秘密鍵")
    args = ap.parse_args()
    if args.live == bool(args.video):
        ap.error("動画か --live のどちらかを指定してください")
    if bool(args.cert) != bool(args.key):
        ap.error("--cert と --key は両方指定してください")
    filming = args.live
    if args.video:
        video = args.video.resolve()
        if not video.is_file():
            ap.error(f"動画がありません: {video}")
        store = store_for(video)
        if store.exists():
            project.update(json.loads(store.read_text()))
    if filming:
        detector = ThreadPoolExecutor(1).submit(live.prepare)
    if args.share:
        password = secrets.token_urlsafe(9)
        print(f"他の端末ではこのURLを開いてください: {'https' if args.cert else 'http'}://{address()}:{args.port}/?key={password}", flush=True)
    uvicorn.run(app, host="0.0.0.0" if args.share else "127.0.0.1", port=args.port, log_level="warning", ssl_certfile=args.cert, ssl_keyfile=args.key)
