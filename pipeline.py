"""固定カメラ映像 -> コート座標の軌跡。LLMは使わない。"""
from functools import reduce

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

LENGTH, WIDTH = 28.0, 15.0  # FIBA (m)。原点は左エンドラインの奥の角
LANDMARKS = [
    ("左奥の角", 0, 0), ("左手前の角", 0, 15), ("右奥の角", 28, 0), ("右手前の角", 28, 15),
    ("センターライン奥", 14, 0), ("センターライン手前", 14, 15),
    ("左エンドラインとペイント奥", 0, 5.05), ("左エンドラインとペイント手前", 0, 9.95),
    ("左フリースローライン奥", 5.8, 5.05), ("左フリースローライン手前", 5.8, 9.95),
    ("右エンドラインとペイント奥", 28, 5.05), ("右エンドラインとペイント手前", 28, 9.95),
    ("右フリースローライン奥", 22.2, 5.05), ("右フリースローライン手前", 22.2, 9.95),
]


def fit_homography(image_pts, court_pts):
    """画像(px) -> コート(m) の射影変換と、クリック点での平均誤差(m)。"""
    src, dst = np.float64(image_pts), np.float64(court_pts)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("対応点が4点以上必要です")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H) > 1e12:
        raise ValueError("位置合わせできません。一直線に並ばない4点以上を選んでください")
    return H, float(np.linalg.norm(project(H, src) - dst, axis=1).mean())


def project(H, pts):
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def foot(H, box):
    return project(H, [((box[0] + box[2]) / 2, box[3])])[0]


def on_court(p, margin=0.5):
    return -margin <= p[0] <= LENGTH + margin and -margin <= p[1] <= WIDTH + margin


class MotionDetector:
    """背景差分。モデル不要だが、密集・影・静止した人に弱い動作確認用。"""

    def __init__(self, path):
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        want = set(np.linspace(0, max(n - 1, 0), 15).astype(int).tolist())
        i = 0
        while cap.grab():  # シークはコーデックによって非常に遅いので順に読む
            if i in want:
                ok, f = cap.retrieve()
                if ok:
                    frames.append(f)
            i += 1
        cap.release()
        if not frames:
            raise ValueError("動画を読み込めません")
        self.bg = np.median(frames, axis=0).astype(np.uint8)

    def __call__(self, frame):
        mask = (reduce(cv2.max, cv2.split(cv2.absdiff(frame, self.bg))) > 35).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        min_area = frame.shape[0] * frame.shape[1] * 0.0002
        return [(x, y, x + w, y + h) for x, y, w, h, a in stats[1:] if a > min_area and h > w * 0.8]


class RFDETRDetector:
    """COCO学習済みRF-DETR。初回に重みをダウンロードする。"""

    def __init__(self, _path, resolution=768, threshold=0.3):
        from rfdetr import RFDETRNano
        # 既定の384では奥の選手が小さすぎるため上げる
        self.model, self.threshold = RFDETRNano(resolution=resolution), threshold

    def __call__(self, frame):
        d = self.model.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=self.threshold)
        return [tuple(map(float, b)) for b, c in zip(d.xyxy, d.class_id) if c == 1]  # 1 = person


DETECTORS = {"rfdetr": RFDETRDetector, "motion": MotionDetector}


def shirt_color(frame, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = frame[max(0, int(y1 + .2 * h)):int(y1 + .5 * h), max(0, int(x1 + .3 * w)):int(x2 - .3 * w)]
    if crop.size == 0:
        return None
    return np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)


LIGHTNESS = 0.3  # 照明や影で大きく揺れる明るさは軽く見る


def color_distance(a, b):
    return float(np.linalg.norm((a - b) * (LIGHTNESS, 1, 1)))


class Tracker:
    """コート座標(m)上の等速予測 + ハンガリアン法。"""

    def __init__(self, max_gap=1.0, color_unit=40.0, color_cap=1.5, memory=15, gate=1.5, blend=0.2):
        # color_unit: 位置1m分のずれとみなすLab色差
        self.color_unit, self.color_cap, self.memory, self.gate, self.blend = color_unit, color_cap, memory, gate, blend
        self.max_gap, self.tracks, self.active = max_gap, [], []

    def update(self, t, points, colors):
        self.active = [k for k in self.active if t - k["t"][-1] <= self.max_gap]
        free = set(range(len(points)))
        if self.active and points:
            cost = np.zeros((len(self.active), len(points)))
            for i, k in enumerate(self.active):
                dt = t - k["t"][-1]
                pred = k["p"][-1] + k["v"] * min(dt, 0.5)
                gate = self.gate + 4.0 * dt
                recent = np.median(k["c"][-self.memory:], axis=0) if k["c"] else None
                for j, p in enumerate(points):
                    d = np.linalg.norm(p - pred)
                    c = 0.0
                    if recent is not None and colors[j] is not None:
                        c = min(color_distance(recent, colors[j]) / self.color_unit, self.color_cap)
                    cost[i, j] = d + c if d < gate else 1e6
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e6:
                    k, dt = self.active[i], t - self.active[i]["t"][-1]
                    if dt > 0:
                        v = (points[j] - k["p"][-1]) / dt
                        v *= min(1, 9 / max(np.linalg.norm(v), 1e-6))
                        k["v"] = (1 - self.blend) * k["v"] + self.blend * v
                    self._add(k, t, points[j], colors[j])
                    free.discard(j)
        for j in free:
            k = {"t": [], "p": [], "c": [], "v": np.zeros(2)}
            self._add(k, t, points[j], colors[j])
            self.tracks.append(k)
            self.active.append(k)

    @staticmethod
    def _add(k, t, p, c):
        k["t"].append(t)
        k["p"].append(p)
        if c is not None:
            k["c"].append(c)


def smooth(t, p, window=0.5):
    """時間窓ごとの直線当てはめ。検出の揺れが走行距離に加算されるのを抑える。"""
    out = p.copy()
    for i, ti in enumerate(t):
        m = np.abs(t - ti) <= window / 2
        if m.sum() >= 3:
            out[i] = np.polyfit(t[m] - ti, p[m], 1)[1]
    return out


def split_teams(tracks):
    data = np.float32([np.median(k["c"], axis=0) if k["c"] else (0, 128, 128) for k in tracks])
    if len(data) < 2:
        return [0] * len(data)
    cv2.setRNGSeed(0)
    _, labels, _ = cv2.kmeans(data, 2, None, (3, 50, 0.1), 5, cv2.KMEANS_PP_CENTERS)
    return labels.ravel().tolist()


def color_gap(a, b):
    return color_distance(np.median(a, axis=0), np.median(b, axis=0)) if a and b else 0.0


def stitch(tracks, max_gap=2.0, max_speed=7.0, max_color=30.0):
    """見失って別番号になった軌跡を、時間・距離・服の色が合う場合だけつなぐ。"""
    done = []
    for k in sorted(tracks, key=lambda k: k["t"][0]):
        best = None
        for e in done:
            gap = k["t"][0] - e["t"][-1]
            if not 0 < gap <= max_gap or color_gap(e["c"][-15:], k["c"][:15]) > max_color:
                continue
            d = np.linalg.norm(k["p"][0] - e["p"][-1])
            if d <= 0.8 + max_speed * gap and (best is None or d < best[0]):
                best = d, e
        if best:
            for key in "tpc":
                best[1][key] += k[key]
        else:
            done.append(k)
    return done


def path_length(t, p, max_gap=1.0):
    """見失っていた区間は実測ではないので距離に入れない。"""
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(step[np.diff(t) <= max_gap].sum())


def build_tracks(frames, H, **options):
    """frames: (時刻, 箱, 服の色) の列。検出と切り離してあるので、保存した検出で調整できる。"""
    tracker = Tracker(**options)
    for t, boxes, colors in frames:
        found = [(foot(H, b), c) for b, c in zip(boxes, colors)]
        found = [(p, c) for p, c in found if on_court(p)]
        tracker.update(t, [p for p, _ in found], [c for _, c in found])
    tracks = [k for k in stitch(tracker.tracks) if k["t"][-1] - k["t"][0] >= 1.0]
    result = []
    for n, (k, team) in enumerate(zip(tracks, split_teams(tracks)), 1):
        t = np.array(k["t"])
        p = smooth(t, np.array(k["p"]))
        gaps = np.diff(t)
        result.append({
            "id": n, "team": team,
            "distance": round(path_length(t, p), 2), "seconds": round(float(gaps[gaps <= 1.0].sum()), 2),
            "points": [[round(float(a), 3), round(float(x), 3), round(float(y), 3)] for a, (x, y) in zip(t, p)],
        })
    return result


def analyze(path, H, detector="rfdetr", fps=10.0, progress=lambda x: None, on_boxes=lambda t, boxes: None):
    detect, seen = DETECTORS[detector](path), []
    cap = cv2.VideoCapture(path)
    total = max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 1)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    i, next_t, duration = 0, 0.0, 0.0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # 可変フレームレート対応
        if i and t <= 0:
            t = i / src_fps
        i, duration = i + 1, t
        if t + 1e-6 < next_t:
            continue
        next_t = max(next_t + 1 / fps, t)
        ok, frame = cap.retrieve()
        if not ok:
            continue
        boxes = detect(frame)
        on_boxes(t, boxes)
        seen.append((t, boxes, [shirt_color(frame, b) for b in boxes]))
        progress(min(i / total, 1))
    cap.release()
    return {"duration": duration, "detector": detector, "tracks": build_tracks(seen, H)}
