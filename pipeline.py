"""固定カメラ映像 -> コート座標の軌跡。LLMは使わない。"""
import heapq
import itertools
import math
from functools import reduce

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import ball
import flight

LENGTH, WIDTH = 28.0, 15.0  # FIBA (m)。原点は左エンドラインの奥の角
HALF = 11.0  # 3x3のハーフコートの奥行き(m)。リングは左の1つだけ
LANDMARKS = [
    ("左奥の角", 0, 0), ("左手前の角", 0, 15), ("右奥の角", 28, 0), ("右手前の角", 28, 15),
    ("センターライン奥", 14, 0), ("センターライン手前", 14, 15),
    ("左エンドラインとペイント奥", 0, 5.05), ("左エンドラインとペイント手前", 0, 9.95),
    ("左フリースローライン奥", 5.8, 5.05), ("左フリースローライン手前", 5.8, 9.95),
    ("右エンドラインとペイント奥", 28, 5.05), ("右エンドラインとペイント手前", 28, 9.95),
    ("右フリースローライン奥", 22.2, 5.05), ("右フリースローライン手前", 22.2, 9.95),
]
HALF_LANDMARKS = [m for m in LANDMARKS if m[1] < HALF] + [("ゴールの反対側の奥の角", HALF, 0), ("ゴールの反対側の手前の角", HALF, 15)]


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


HOOPS = [(1.575, 7.5), (LENGTH - 1.575, 7.5)]  # リング中心の真下
RIM_HEIGHT = 3.05


def camera(H, size):
    """床の射影変換から、高さも扱える3x4の投影行列を求める。

    画素が正方で光軸が画像の中心を通ると仮定する。切り抜いた映像や歪みの強い映像では成り立たない。
    """
    cx, cy = size[0] / 2, size[1] / 2
    M = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]]) @ np.linalg.inv(H)
    a, b = M[:, 0], M[:, 1]
    # 床の2軸は直交し長さが等しい、という2条件から焦点距離fを最小二乗で求める (w = 1/f^2)
    A = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    B = -np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    w = float(A @ B / max(A @ A, 1e-12))
    if not w > 0:
        return None
    K = np.diag([w ** -0.5, w ** -0.5, 1.0])
    M = np.linalg.inv(K) @ M
    M *= 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    # 画面の下端中央に映る床は、必ずカメラの前にある
    q = H @ [cx, size[1], 1]
    if (M @ (q / q[2]))[2] < 0:
        M = -M
    up = np.cross(M[:, 0], M[:, 1])
    R = np.column_stack([M[:, 0], M[:, 1], up])
    if (-np.linalg.inv(R) @ M[:, 2])[2] < 0:  # カメラは床より上にある
        up = -up
    P = K @ np.column_stack([M[:, 0], M[:, 1], up, M[:, 2]])
    return P + np.outer([cx, cy, 0], P[2])


def hoops(H, size, half=False):
    """画面に映るリングの [x, y, 半径(px), HOOPSの番号]。求められなければ空。"""
    P = camera(H, size)
    if P is None:
        return []
    out = []
    for n, (x, y) in enumerate(HOOPS[:1] if half else HOOPS):
        ring = [(x + dx, y + dy) for dx, dy in ((0, 0), (.225, 0), (-.225, 0), (0, .225), (0, -.225))]
        q = np.array([P @ [u, v, RIM_HEIGHT, 1] for u, v in ring])
        if (q[:, 2] <= 0).any():
            continue
        q = q[:, :2] / q[:, 2:]
        if 0 <= q[0][0] <= size[0] and 0 <= q[0][1] <= size[1]:
            out.append([round(float(v), 1) for v in (*q[0], np.abs(q[1:, 0] - q[0][0]).max())] + [n])
    return out


def on_court(p, half=False, margin=0.5):
    return -margin <= p[0] <= (HALF if half else LENGTH) + margin and -margin <= p[1] <= WIDTH + margin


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
        return [(x, y, x + w, y + h) for x, y, w, h, a in stats[1:] if a > min_area and h > w * 0.8], []


class RFDETRDetector:
    """COCO学習済みRF-DETR。初回に重みをダウンロードする。"""

    def __init__(self, _path, resolution=768, threshold=0.3):
        from rfdetr import RFDETRNano
        # 既定の384では奥の選手が小さすぎるため上げる
        self.model, self.threshold = RFDETRNano(resolution=resolution), threshold

    def __call__(self, frame):
        d = self.model.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=0.05)
        found = list(zip(d.xyxy.tolist(), d.confidence.tolist(), d.class_id.tolist()))
        people = [tuple(b) for b, s, c in found if c == 1 and s >= self.threshold]
        # ボールは弱い候補も残し、時間のつながりで選ぶ (ball.py)
        return people, [(*b, s) for b, s, c in found if c == 37]


DETECTORS = {"rfdetr": RFDETRDetector, "motion": MotionDetector}


def shirt_color(frame, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = frame[max(0, int(y1 + .2 * h)):int(y1 + .5 * h), max(0, int(x1 + .3 * w)):int(x2 - .3 * w)]
    if crop.size == 0:
        return None
    # 背番号や白いTシャツ、影が混ざるので、鮮やかな側の半分の画素だけを使う
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    vivid = np.hypot(lab[:, 1] - 128, lab[:, 2] - 128)
    return np.median(lab[vivid >= np.median(vivid)], axis=0)


def look(frame, box):
    """頭・胴・腰・脚それぞれの色の分布。上着が同じ味方どうしを見分ける手がかりにする。"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    out = []
    for top, bottom in ((0, .18), (.18, .5), (.45, .68), (.68, 1)):
        crop = frame[max(0, int(y1 + top * h)):int(y1 + bottom * h), max(0, int(x1 + .2 * w)):int(x1 + .8 * w)]
        if crop.size == 0:
            return None
        hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)], [0, 1, 2], None, [4, 6, 6], [0, 256, 80, 180, 60, 200]).ravel()
        out.append(np.sqrt(hist / max(hist.sum(), 1)))
    return np.concatenate(out)


LIGHTNESS = 0.3  # 照明や影で大きく揺れる明るさは軽く見る


def color_distance(a, b):
    return float(np.linalg.norm((a - b) * (LIGHTNESS, 1, 1)))


class Tracker:
    """コート座標(m)上の等速予測 + ハンガリアン法。"""

    def __init__(self, max_gap=1.0, color_unit=40.0, color_cap=1.5, memory=15, gate=1.5, blend=0.2):
        # color_unit: 位置1m分のずれとみなすLab色差
        self.color_unit, self.color_cap, self.memory, self.gate, self.blend = color_unit, color_cap, memory, gate, blend
        self.max_gap, self.tracks, self.active = max_gap, [], []

    def update(self, t, points, colors, looks=None):
        looks = looks or [None] * len(points)
        self.active = [k for k in self.active if t - k["t"][-1] <= self.max_gap]
        free = set(range(len(points)))
        if self.active and points:
            cost = np.zeros((len(self.active), len(points)))
            for i, k in enumerate(self.active):
                dt = t - k["t"][-1]
                pred = k["p"][-1] + k["v"] * min(dt, 0.5)
                gate = self.gate + 4.0 * dt
                recent = [c for c in k["c"][-self.memory:] if c is not None]
                recent = np.median(recent, axis=0) if recent else None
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
                    self._add(k, t, points[j], colors[j], looks[j])
                    free.discard(j)
        for j in free:
            k = {"t": [], "p": [], "c": [], "f": [], "v": np.zeros(2)}
            self._add(k, t, points[j], colors[j], looks[j])
            self.tracks.append(k)
            self.active.append(k)

    @staticmethod
    def _add(k, t, p, c, f):
        k["t"].append(t)
        k["p"].append(p)
        k["c"].append(c)
        k["f"].append(f)


def smooth(t, p, window=0.5):
    """時間窓ごとの直線当てはめ。検出の揺れが走行距離に加算されるのを抑える。"""
    out = p.copy()
    for i, ti in enumerate(t):
        m = np.abs(t - ti) <= window / 2
        if m.sum() >= 3:
            out[i] = np.polyfit(t[m] - ti, p[m], 1)[1]
    return out


def split_teams(tracks, step=0.5):
    """服の色で2チームに分ける。審判や控えなど、どちらでもない人は -1。

    色の組の決め方は、同じ時刻に映る両チームの人数がそろうものを選ぶ。
    """
    if len(tracks) < 2:
        return [0] * len(tracks)
    data = np.float32([np.median(k["c"], axis=0) if k["c"] else (0, 128, 128) for k in tracks]) * np.float32([LIGHTNESS, 1, 1])
    times = np.arange(min(k["t"][0] for k in tracks), max(k["t"][-1] for k in tracks) + step, step)
    seen = np.array([[k["t"][0] <= t <= k["t"][-1] for t in times] for k in tracks])
    best = None
    for n in range(2, min(5, len(data)) + 1):
        cv2.setRNGSeed(0)
        _, labels, _ = cv2.kmeans(data, n, None, (3, 50, 0.1), 10, cv2.KMEANS_PP_CENTERS)
        count = np.array([seen[labels.ravel() == i].sum(axis=0) for i in range(n)])
        for i in range(n):
            for j in range(i + 1, n):
                a, b = count[i], count[j]
                rest = count.sum(axis=0) - a - b
                score = float((2 * np.minimum(a, b) - np.abs(a - b) - .5 * rest).mean()) - .1 * n
                if best is None or score > best[0]:
                    best = score, [{i: 0, j: 1}.get(int(v), -1) for v in labels.ravel()]
    return best[1]


def pieces(track):
    """見失った所で切り、つなぎ直しに使う特徴を付ける。重なった直後は別人を追っていることがあるため。"""
    t, p = np.array(track["t"]), np.array(track["p"])
    if len(t) < 2:
        return []
    cuts = np.flatnonzero(np.diff(t) > 1.5 * np.median(np.diff(t))) + 1
    out = []
    for i, j in zip([0, *cuts], [*cuts, len(t)]):
        if j - i < 2:
            continue
        shirts, looks = ([v for v in track[key][i:j] if v is not None] for key in "cf")
        out.append({"t": t[i:j], "p": p[i:j], "c": shirts, "shirt": np.median(shirts, axis=0) if shirts else None,
                    "look": np.mean(looks, axis=0) if looks else None, "in": velocity(t[i:j] - t[i], p[i:j]), "out": velocity(t[j - 1] - t[i:j], p[i:j])})
    return out


def velocity(away, p, window=0.5, limit=6.0):
    """端から window 秒の平均速度 (m/秒)。away: 端からの経過時間"""
    m = away <= window
    if m.sum() < 3:
        return np.zeros(2)
    t = away[m] if away[0] == 0 else -away[m]
    v = np.polyfit(t - t.mean(), p[m], 1)[0]
    return v * min(1, limit / max(np.linalg.norm(v), 1e-6))


def merge(a, b):
    """断片の集まりを1つにする。色は長さで重み付けした平均。"""
    out = {"parts": sorted(a["parts"] + b["parts"], key=lambda k: k["t"][0])}
    for key in ("shirt", "look"):
        (x, m), (y, n) = a[key], b[key]
        out[key] = (y, n) if x is None else (x, m) if y is None else ((x * m + y * n) / (m + n), m + n)
    return out


def misfit(a, b, overlap=0.3, reach=7.0, longest=5.0):
    """2つの集まりが同じ人だとしたときの不自然さ。同じ時刻に両方が映っているなら別人。"""
    A, B = a["parts"], b["parts"]
    if B[0]["t"][0] - A[-1]["t"][-1] > longest or A[0]["t"][0] - B[-1]["t"][-1] > longest:
        return math.inf
    order = sorted([(k["t"][0], 0, k) for k in A] + [(k["t"][0], 1, k) for k in B], key=lambda o: o[:2])
    move = 0.0
    for (_, x, u), (_, y, v) in zip(order, order[1:]):
        gap = v["t"][0] - u["t"][-1]
        if x == y:
            continue
        if gap < -overlap or gap > longest:
            return math.inf
        gap = max(gap, 0)
        half = min(gap, 0.6) / 2
        d = math.dist(v["p"][0] - v["in"] * half, u["p"][-1] + u["out"] * half)
        if d > 1.2 + reach * gap:
            return math.inf
        move = max(move, min(d / (0.8 + 1.5 * gap), 3.0) + 0.3 * gap)
    (sa, _), (sb, _), (la, _), (lb, _) = a["shirt"], b["shirt"], a["look"], b["look"]
    shirt = color_distance(sa, sb) / 20 if sa is not None and sb is not None else 0.5
    look = 2 * float(np.linalg.norm(la - lb)) if la is not None and lb is not None else 1.4
    return move + shirt + look


def stitch(tracks, limit=6.0):
    """軌跡をいったん断片に分け、動きと服の色が合う組から順に同じ人としてまとめる。"""
    groups = {n: {"parts": [k], "shirt": (k["shirt"], len(k["t"])), "look": (k["look"], len(k["t"]))}
              for n, k in enumerate(k for track in tracks for k in pieces(track))}
    heap = [(cost, i, j) for i, j in itertools.combinations(groups, 2) if (cost := misfit(groups[i], groups[j])) <= limit]
    heapq.heapify(heap)
    new = len(groups)
    while heap:
        _, i, j = heapq.heappop(heap)
        if i not in groups or j not in groups:
            continue
        joined = merge(groups.pop(i), groups.pop(j))
        for n, g in groups.items():
            if (cost := misfit(g, joined)) <= limit:
                heapq.heappush(heap, (cost, n, new))
        groups[new] = joined
        new += 1
    out = []
    for group in groups.values():
        parts = group["parts"]
        t, first = np.unique(np.concatenate([k["t"] for k in parts]), return_index=True)
        out.append({"t": t, "p": np.concatenate([k["p"] for k in parts])[first], "c": [c for k in parts for c in k["c"]]})
    return sorted(out, key=lambda k: k["t"][0])


def path_length(t, p, max_gap=1.0):
    """見失っていた区間は実測ではないので距離に入れない。"""
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(step[np.diff(t) <= max_gap].sum())


def build_tracks(frames, H, half=False, **options):
    """frames: (時刻, 箱, 服の色, 色の分布) の列。検出と切り離してあるので、保存した検出で調整できる。"""
    tracker = Tracker(**options)
    for t, *seen in frames:
        found = [(foot(H, box), *rest) for box, *rest in zip(*seen)]
        found = [f for f in found if on_court(f[0], half)]
        tracker.update(t, *([f[n] for f in found] for n in range(len(seen))))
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


def analyze(path, H, detector="rfdetr", half=False, fps=10.0, progress=lambda x: None, on_boxes=lambda t, boxes: None):
    detect, seen, balls = DETECTORS[detector](path), [], []
    cap = cv2.VideoCapture(path)
    total = max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 1)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280
    frame_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720
    rims = hoops(H, (frame_width, frame_height), half)
    # 飛んでいるボールは、毎秒30コマ・幅1280px程度に抑えた映像で別に探す
    small, every = min(1.0, 1280 / frame_width), max(round(src_fps / 30), 1)
    size = max((r[2] for r in rims), default=0) / .225 * flight.BALL
    air = flight.Blobs(size * small, src_fps / every) if size * small >= 6 else None  # 小さすぎると雑音と区別できない
    i, next_t, duration = 0, 0.0, 0.0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # 可変フレームレート対応
        if i and t <= 0:
            t = i / src_fps
        i, duration = i + 1, t
        due, chase = t + 1e-6 >= next_t, air is not None and i % every == 0
        if not due and not chase:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        if chase:
            air.add(t, frame if small == 1 else cv2.resize(frame, None, fx=small, fy=small, interpolation=cv2.INTER_AREA))
        if not due:
            continue
        next_t = max(next_t + 1 / fps, t)
        boxes, found = detect(frame)
        balls.append((t, found))
        on_boxes(t, boxes)
        seen.append((t, boxes, [shirt_color(frame, b) for b in boxes], [look(frame, b) for b in boxes]))
        progress(min(i / total, 1))
    cap.release()
    people = [boxes for _, boxes, *_ in seen]
    feet = [[foot(H, b) for b in boxes] for boxes in people]
    flying = []
    if air is not None and seen:
        blobs = [(t, x / small, y / small) for t, x, y in air.finish()]
        flying = flight.flights(blobs, [t for t, *_ in seen], people, feet, rims, size)
    return {"duration": duration, "detector": detector, "tracks": build_tracks(seen, H, half), "hoops": rims, "flights": flying,
            "ball": ball.locate(balls, people, feet, frame_width, flying)}
