"""固定カメラ映像 -> コート座標の軌跡。LLMは使わない。"""
import bisect
import heapq
import itertools
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import reduce

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import ball
import edits
import flight
import jersey
import scout
import tactics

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
        import torch
        from rfdetr import RFDETRNano
        # 既定の384では奥の選手が小さすぎるため上げる
        model = RFDETRNano(resolution=resolution)
        # GPUでは半精度にする。見つかるものはほぼ変わらず、3割ほど速い
        half = torch.device(model.model.device).type != "cpu"
        self.model, self.threshold = model.inference(compile=False, dtype=torch.float16 if half else torch.float32), threshold

    def __call__(self, frame):
        d = self.model.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=0.05, include_source_image=False)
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

    def update(self, t, points, colors, looks=None, numbers=None):
        looks, numbers = looks or [None] * len(points), numbers or [None] * len(points)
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
                    self._add(k, t, points[j], colors[j], looks[j], numbers[j])
                    free.discard(j)
        for j in free:
            k = {"t": [], "p": [], "c": [], "f": [], "n": [], "v": np.zeros(2)}
            self._add(k, t, points[j], colors[j], looks[j], numbers[j])
            self.tracks.append(k)
            self.active.append(k)

    @staticmethod
    def _add(k, t, p, c, f, n):
        k["t"].append(t)
        k["p"].append(p)
        k["c"].append(c)
        k["f"].append(f)
        k["n"].append(n)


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

    色の組の決め方は、同じ時刻に映る両チームの人数がそろうものを選ぶ。ずれを重く見ないと、審判を片方のチームに含めてしまう。
    """
    if len(tracks) < 2:
        return [0] * len(tracks)
    data = np.float32([np.median(k["c"], axis=0) if k["c"] else (0, 128, 128) for k in tracks]) * np.float32([LIGHTNESS, 1, 1])
    times = np.arange(min(k["t"][0] for k in tracks), max(k["t"][-1] for k in tracks) + step, step)
    # 見失っていた間は数えない。離れた断片をつないだ軌跡を、ずっと映っていた人として数えると、人数の比べ方が狂う
    seen = np.zeros((len(tracks), len(times)), bool)
    for row, k in zip(seen, tracks):
        i = np.searchsorted(k["t"], times)
        near = np.minimum(np.abs(times - np.asarray(k["t"])[np.maximum(i - 1, 0)]), np.abs(times - np.asarray(k["t"])[np.minimum(i, len(k["t"]) - 1)]))
        row[:] = near <= step
    best = None
    for n in range(2, min(5, len(data)) + 1):
        cv2.setRNGSeed(0)
        _, labels, _ = cv2.kmeans(data, n, None, (3, 50, 0.1), 10, cv2.KMEANS_PP_CENTERS)
        count = np.array([seen[labels.ravel() == i].sum(axis=0) for i in range(n)])
        for i in range(n):
            for j in range(i + 1, n):
                a, b = count[i], count[j]
                rest = count.sum(axis=0) - a - b
                score = float((2 * np.minimum(a, b) - 2 * np.abs(a - b) - .5 * rest).mean()) - .1 * n
                if best is None or score > best[0]:
                    best = score, [{i: 0, j: 1}.get(int(v), -1) for v in labels.ravel()]
    return best[1]




class Shirts:
    """同じ番号の相手選手と区別するため、この映像の両チームの服の色のどちらに近いかを見る。

    チーム間の色の差は映像によって違うので、決まった基準では分けられない。
    """

    def __init__(self, tracks):
        teams = split_teams(tracks) if len(tracks) > 1 else []
        colors = [[c for k, team in zip(tracks, teams) if team == n for c in k["c"] if c is not None] for n in (0, 1)]
        self.teams = [np.median(c, axis=0) for c in colors] if all(colors) else []

    def side(self, color):
        return min(range(len(self.teams)), key=lambda n: color_distance(self.teams[n], color), default=0)

    def same(self, a, b):
        return self.side(a) == self.side(b)


def reading(n):
    """読めた番号。読めなければ None。"""
    if n is None:
        return None
    best = int(np.argmax(n[:jersey.NONE]))
    return best if n[best] >= jersey.SURE else None


def swaps(track, crowd, shirts, least=3):
    """追っている相手が途中で入れ替わった所。読めた背番号か服の色が変わったら、その間で他の選手に最も近づいた時点とする。"""
    runs = []
    for i, n in enumerate(track["n"]):
        n, c = reading(n), track["c"][i]
        if n is None or c is None:
            continue
        who = n, shirts.side(c)
        if runs and runs[-1]["who"] == who:
            runs[-1]["count"] += 1
            runs[-1]["last"] = i
        else:
            runs.append({"who": who, "count": 1, "first": i, "last": i})
    steady = []
    for run in runs:
        if run["count"] < least:  # 読み違い
            continue
        if steady and steady[-1]["who"] == run["who"]:
            steady[-1]["last"] = run["last"]
        else:
            steady.append(run)
    cuts = []
    for a, b in zip(steady, steady[1:]):
        near = lambda i: min((math.dist(track["p"][i], p) for k, p in crowd[track["t"][i]] if k is not track), default=math.inf)
        cuts.append(min(range(a["last"] + 1, b["first"] + 1), key=near))
    return cuts


def pieces(track, crowd, shirts):
    """見失った所と、人が入れ替わった所で切り、つなぎ直しに使う特徴を付ける。重なった直後は別人を追っていることがあるため。"""
    t, p = np.array(track["t"]), np.array(track["p"])
    if len(t) < 2:
        return []
    cuts = sorted({*(np.flatnonzero(np.diff(t) > 1.5 * np.median(np.diff(t))) + 1).tolist(), *swaps(track, crowd, shirts)})
    out = []
    for i, j in zip([0, *cuts], [*cuts, len(t)]):
        if j - i < 2:
            continue
        colors, looks = ([v for v in track[key][i:j] if v is not None] for key in "cf")
        votes = np.zeros(jersey.NONE)
        for n in track["n"][i:j]:
            if reading(n) is not None:
                votes[reading(n)] += 1
        out.append({"t": t[i:j], "p": p[i:j], "c": colors, "shirt": np.median(colors, axis=0) if colors else None, "votes": votes,
                    "look": np.mean(looks, axis=0) if looks else None, "in": velocity(t[i:j] - t[i], p[i:j]), "out": velocity(t[j - 1] - t[i:j], p[i:j])})
    return out


def number(votes, least=3):
    """票の集まりから決めた背番号。決められなければ None。"""
    best = int(votes.argmax())
    return best if votes[best] >= least and votes[best] >= .6 * votes.sum() else None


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
    out = {"parts": sorted(a["parts"] + b["parts"], key=lambda k: k["t"][0]), "votes": a["votes"] + b["votes"]}
    for key in ("shirt", "look"):
        (x, m), (y, n) = a[key], b[key]
        out[key] = (y, n) if x is None else (x, m) if y is None else ((x * m + y * n) / (m + n), m + n)
    return out


def misfit(a, b, shirts, overlap=0.3, reach=7.0, longest=5.0):
    """2つの集まりが同じ人だとしたときの不自然さ。同じ時刻に両方が映っているなら別人。"""
    A, B = a["parts"], b["parts"]
    na, nb = number(a["votes"]), number(b["votes"])
    if None not in (na, nb):
        if na != nb or not shirts.same(a["shirt"][0], b["shirt"][0]):
            return math.inf
        # 同じ番号と色なら、長く見失っていても同じ人。同時に2人映っていないことだけを確かめる
        spans = sorted((k["t"][0], k["t"][-1], n) for n, g in enumerate((A, B)) for k in g)
        if any(x != y and v < u - overlap for (_, u, x), (v, _, y) in zip(spans, spans[1:])):
            return math.inf
        return color_distance(a["shirt"][0], b["shirt"][0]) / 20 - 5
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


def group(part):
    size = len(part["t"])
    return {"parts": [part], "votes": part["votes"], "shirt": (part["shirt"], size), "look": (part["look"], size)}


def join(groups, shirts, limit):
    """動き・服の色・背番号が合う組から順に、同じ人としてまとめる。"""
    groups = dict(enumerate(groups))
    heap = [(cost, i, j) for i, j in itertools.combinations(groups, 2) if (cost := misfit(groups[i], groups[j], shirts)) <= limit]
    heapq.heapify(heap)
    new = len(groups)
    while heap:
        _, i, j = heapq.heappop(heap)
        if i not in groups or j not in groups:
            continue
        joined = merge(groups.pop(i), groups.pop(j))
        for n, g in groups.items():
            if (cost := misfit(g, joined, shirts)) <= limit:
                heapq.heappush(heap, (cost, n, new))
        groups[new] = joined
        new += 1
    return list(groups.values())


def same_player(groups, shirts, overlap=0.3):
    """同じ番号・同じ服なのに分かれている集まりを1人にする。

    別人の断片が混ざると、同時に2人映っていることになり join ではまとまらない。
    重なる断片は、その番号がよく読めた方を残し、残りは持ち主を探し直すためにばらす。
    """
    out, done = [], set()
    for i, a in enumerate(groups):
        n = number(a["votes"])
        if i in done:
            continue
        same = [k for k in range(i + 1, len(groups)) if n is not None and k not in done and number(groups[k]["votes"]) == n
                and shirts.same(a["shirt"][0], groups[k]["shirt"][0])]
        if not same:
            out.append(a)
            continue
        done.update(same)
        kept = []
        for part in sorted((p for k in (i, *same) for p in groups[k]["parts"]), key=lambda p: (-p["votes"][n], -len(p["t"]))):
            if all(min(part["t"][-1], k["t"][-1]) - max(part["t"][0], k["t"][0]) <= overlap for k in kept):
                kept.append(part)
            else:
                out.append(group(part))
        out.append(reduce(merge, map(group, kept)))
    return out


def fill(groups, shirts, regular=0.4, overlap=0.3, reach=7.0):
    """番号の分からない断片の持ち主を、同じチームでその間に映っていない人が1人だけなら、その人に決める。"""
    if not shirts.teams or not groups:
        return groups
    length = max(g["parts"][-1]["t"][-1] for g in groups) - min(g["parts"][0]["t"][0] for g in groups)
    seconds = lambda g: sum(k["t"][-1] - k["t"][0] for k in g["parts"])
    # 審判の服のしわも番号に読めることがあるので、2チームの人だけを名簿に入れる
    teams = split_teams([{"t": np.concatenate([k["t"] for k in g["parts"]]), "c": [c for k in g["parts"] for c in k["c"]]} for g in groups])
    roster = [g for g, team in zip(groups, teams) if team >= 0 and number(g["votes"]) is not None and seconds(g) >= regular * length]
    rest = [k for g in groups if not any(g is r for r in roster) for k in g["parts"]]
    left = []

    def fits(g, part):
        """映っている時間が重ならず、前後の位置から走って間に合うか"""
        for k in g["parts"]:
            if min(part["t"][-1], k["t"][-1]) - max(part["t"][0], k["t"][0]) > overlap:
                return False
        before = max((k for k in g["parts"] if k["t"][0] <= part["t"][0]), key=lambda k: k["t"][0], default=None)
        after = min((k for k in g["parts"] if k["t"][0] > part["t"][0]), key=lambda k: k["t"][0], default=None)
        near = lambda a, b: math.dist(a["p"][-1], b["p"][0]) <= 1.2 + reach * max(b["t"][0] - a["t"][-1], 0)
        return (before is None or near(before, part)) and (after is None or near(part, after))

    for part in sorted(rest, key=lambda k: -len(k["t"])):
        color, n, home = part["shirt"], number(part["votes"]), None
        if color is not None and color_distance(color, shirts.teams[shirts.side(color)]) < 20:
            mates = [i for i, g in enumerate(roster) if shirts.same(g["shirt"][0], color)]
            free = [i for i in mates if fits(roster[i], part)]
            # 同じチームの誰の番号でもなければ、読み違いとみなす
            others = {number(roster[i]["votes"]) for i in mates if i not in free}
            if len(mates) >= 2 and len(free) == 1 and n not in others:
                home = free[0]
        if home is None:
            left.append(part)
        else:
            roster[home] = merge(roster[home], group(part))
    return roster + join([group(k) for k in left], shirts, 6.0)


def single_digits(tracks):
    """9が99に見えるような読み違いを直す。ゾロ目より1桁の方がずっと多く読めていれば、同じ番号とみなす。"""
    seen = np.zeros(jersey.NONE)
    for track in tracks:
        for n in track["n"]:
            if reading(n) is not None:
                seen[reading(n)] += 1
    twins = [n for n in range(1, 10) if seen[n] > 2 * seen[11 * n]]
    for track in tracks:
        for i, n in enumerate(track["n"]):
            if n is not None:
                n = track["n"][i] = np.array(n, float)
                for d in twins:
                    n[d], n[11 * d] = n[d] + n[11 * d], 0


def stitch(tracks, limit=6.0):
    """軌跡をいったん断片に分け、同じ人の断片をまとめ直す。"""
    single_digits(tracks)
    crowd = {}
    for track in tracks:
        for t, p in zip(track["t"], track["p"]):
            crowd.setdefault(t, []).append((track, p))
    shirts = Shirts(tracks)
    groups = join([group(k) for track in tracks for k in pieces(track, crowd, shirts)], shirts, limit)
    groups = fill(join(same_player(groups, shirts), shirts, limit), shirts)
    out = []
    for g in groups:
        parts = g["parts"]
        t, first = np.unique(np.concatenate([k["t"] for k in parts]), return_index=True)
        out.append({"t": t, "p": np.concatenate([k["p"] for k in parts])[first], "c": [c for k in parts for c in k["c"]], "number": number(g["votes"], 10)})  # 名前として見せるのは、十分に読めた番号だけ
    return sorted(out, key=lambda k: k["t"][0])


def path_length(t, p, max_gap=1.0):
    """見失っていた区間は実測ではないので距離に入れない。"""
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(step[np.diff(t) <= max_gap].sum())


def adopt(tracks, share=0.25, fast=7.0, seen=0.7, long=3.0):
    """名前のない短い断片を、その間だけ見失っていた選手の軌跡に足す。行き先が1人に決まるものだけ。

    share: 両方が映っている割合の上限。fast: 前後の位置から届く速さ(m/秒)
    seen, long: 「1人だけいない」とみなす、ほかの味方が映っている割合と、断片の長さ(秒)
    """
    for part in [k for k in tracks if k["team"] >= 0 and not k["name"]]:
        fit = []
        for k in tracks:
            if k["team"] != part["team"] or not k["name"]:
                continue
            times = [p[0] for p in k["points"]]
            there = set(times)
            new = [p for p in part["points"] if p[0] not in there]
            if not new or 1 - len(new) / len(part["points"]) > share:
                continue
            a, b = bisect.bisect_left(times, new[0][0]), bisect.bisect_left(times, new[-1][0])
            ends = [(new[0], k["points"][a - 1])] * (a > 0) + [(new[-1], k["points"][min(b, len(times) - 1)])] * (b < len(times))
            # ほかの味方が見えていて1人だけいないなら、直前に別の人と取り違えて位置が離れていても、その人とみなす
            span = {p[0] for p in part["points"]}
            others = [len(span & {p[0] for p in m["points"]}) / len(span) for m in tracks if m is not k and m["team"] == k["team"] and m["name"]]
            only = len(others) >= 2 and min(others) >= seen and part["points"][-1][0] - part["points"][0][0] >= long
            if only or all(math.dist(p[1:], q[1:]) <= 1.5 + fast * abs(p[0] - q[0]) for p, q in ends):
                fit.append((k, new))
        if len(fit) == 1:
            k, new = fit[0]
            k["points"] = sorted(k["points"] + new)
            edits.measure(k)
            tracks.remove(part)
    return tracks


def build_tracks(frames, H, half=False, **options):
    """frames: (時刻, 箱, 服の色, 色の分布, 背番号の確率) の列。検出と切り離してあるので、保存した検出で調整できる。"""
    tracker = Tracker(**options)
    for t, *seen in frames:
        found = [(foot(H, box), *rest) for box, *rest in zip(*seen)]
        found = [f for f in found if on_court(f[0], half)]
        tracker.update(t, *([f[n] for f in found] for n in range(len(seen))))
    tracks = [k for k in stitch(tracker.tracks) if k["t"][-1] - k["t"][0] >= 1.0]
    result = []
    shortest = min(15.0, 0.4 * (max((k["t"][-1] for k in tracks), default=0) - min((k["t"][0] for k in tracks), default=0)))
    least = shortest / max(np.median(np.diff([t for t, *_ in frames])), 1e-3) if len(frames) > 1 else 0
    for n, (k, team) in enumerate(zip(tracks, split_teams(tracks)), 1):
        t = np.array(k["t"])
        # 短い断片の番号は読み違いが多く、審判などに番号はない
        named = k["number"] is not None and team >= 0 and t[-1] - t[0] >= shortest and len(t) >= least
        p = smooth(t, np.array(k["p"]))
        gaps = np.diff(t)
        result.append({
            "id": n, "team": team, "name": f"#{k['number']}" if named else "",
            "distance": round(path_length(t, p), 2), "seconds": round(float(gaps[gaps <= 1.0].sum()), 2),
            "points": [[round(float(a), 3), round(float(x), 3), round(float(y), 3)] for a, (x, y) in zip(t, p)],
        })
    return adopt(result)


def frame_rate(cap):
    """ブラウザーの録画には、コマ数ではなく時刻の刻み(1000など)が書かれていることがある。"""
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if 1 <= fps <= 240 else 30


def deep(cap):
    """10ビットの映像か。iPhoneのHDRがこれに当たる"""
    kind = int(cap.get(cv2.CAP_PROP_CODEC_PIXEL_FORMAT))
    return kind & 0xffff == 0x3359 and kind >> 24 & 0xff == 10  # FFmpegの yuv4??p10le の印 (Y, 3, *, 10)


class Deep:
    """10ビットの映像を読む。使い方は cv2.VideoCapture と同じ。

    OpenCVで読むと明るい所が白く飛び、ボールや背番号が見つかりにくくなる。
    """

    def __init__(self, path, cap):
        import av
        self.file, self.cap = av.open(path), cap
        self.stream = self.file.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        self.frames, self.now = self.file.decode(self.stream), None
        self.turn = 0
        ok, sample = cap.read()
        if ok:  # 端末を縦や逆さにして撮った映像は、OpenCVと同じ向きに直す
            with av.open(path) as again:
                first = next(again.decode(video=0)).to_ndarray(format="bgr24")
            small = lambda f: cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA).astype(float)
            turns = [n for n in range(4) if np.rot90(first, n).shape == sample.shape]
            self.turn = min(turns, key=lambda n: np.abs(small(np.rot90(first, n)) - small(sample)).mean(), default=0)

    def get(self, key):
        return self.now.time * 1000 if key == cv2.CAP_PROP_POS_MSEC else self.cap.get(key)

    def grab(self):
        self.now = next(self.frames, None)
        return self.now is not None

    def retrieve(self):
        frame = self.now.to_ndarray(format="bgr24")
        return True, np.ascontiguousarray(np.rot90(frame, self.turn)) if self.turn else frame

    def release(self):
        self.file.close()
        self.cap.release()


def opened(path):
    cap = cv2.VideoCapture(path)
    return Deep(path, cap) if deep(cap) else cap


def closeups(H, size, half=False, up=4.0, wide=1.5, lap=0.04):
    """ボールを大きいまま探すための、コートのまわりを横に分けた範囲 [(x1, y1, x2, y2)]。

    up: コートの奥の端から上へ含める高さ(m)。wide: 1枚の横縦比の上限。lap: 継ぎ目の重なり(幅に対する比)
    """
    back, (w, h) = np.linalg.inv(H), size
    grid = np.array([(x, y) for x in np.linspace(0, HALF if half else LENGTH, 29) for y in np.linspace(0, WIDTH, 16)])
    seen = project(back, grid)
    inside = (seen >= 0).all(1) & (seen[:, 0] <= w) & (seen[:, 1] <= h)  # 手前の角は画面の外のことがある
    if not inside.any():
        return []
    seen, grid = seen[inside], grid[inside]
    far = seen[:, 1].argmin()
    # 奥行きの向きは縮んで見えるので、長く見える方を、その場所の1mとする
    meter = max(math.dist(seen[far], p) for p in project(back, grid[far] + np.array([(.5, 0), (0, .5)]))) * 2
    (x1, y1), (x2, y2) = seen.min(0), seen.max(0)
    x1, y1, x2, y2 = max(0, x1 - meter), max(0, y1 - up * meter), min(w, x2 + meter), min(h, y2 + meter)
    if x2 - x1 < 64 or y2 - y1 < 64:
        return []
    n = max(1, math.ceil((x2 - x1) / (y2 - y1) / wide))
    step, more = (x2 - x1) / n, lap * (x2 - x1) / 2 if n > 1 else 0
    return [tuple(round(v) for v in (max(x1, x1 + i * step - more), y1, min(x2, x1 + (i + 1) * step + more), y2)) for i in range(n)]


def together(balls, near=0.6):
    """全体と拡大の両方で見つかった同じボールを、信頼度の高い方だけにする。"""
    kept = []
    for b in sorted(balls, key=lambda b: -b[4]):
        x, y = ball.center(b)
        if not any(math.dist((x, y), ball.center(k)) <= near * max(k[2] - k[0], k[3] - k[1], b[2] - b[0]) for k in kept):
            kept.append(b)
    return kept


WIDE = 1920  # px。これより大きいコマは、先になめらかに縮める。検出器は間引いて縮めるので、4Kのままではボールがつぶれる


CLOSE = 1000  # px。拡大して探すときの1枚の長辺


class Analyzer:
    """映像を1コマずつ受け取って溜める。snapshot() はいつでも呼べ、そこまでの分を compile() に渡せる形で返す。

    人とボールの検出と、毎コマの飛球探しは、それぞれ別のスレッドで進める。結果の順は、1つずつ行ったときと変わらない。
    """

    def __init__(self, detect, H, half, size, src_fps, fps=10.0, on_boxes=lambda t, boxes: None, close=False):
        self.parts = closeups(H, size, half) if close else []
        self.detect, self.H, self.half, self.width, self.fps, self.on_boxes = detect, H, half, size[0], fps, on_boxes
        self.rims = hoops(H, size, half)
        self.reader = jersey.Reader()
        # 飛んでいるボールは、毎秒30コマ・幅1280px程度に抑えた映像で別に探す
        self.less = min(1.0, WIDE / self.width)
        self.small, self.every = min(1.0, 1280 / self.width), max(round(src_fps / 30), 1)
        self.ball = max((r[2] for r in self.rims), default=0) / .225 * flight.BALL
        self.air = flight.Blobs(self.ball * self.small, src_fps / self.every) if self.ball * self.small >= 6 else None  # 小さすぎると雑音と区別できない
        self.nets = flight.Nets(self.rims, self.small)
        self.seen, self.balls = [], []
        self.i, self.t, self.next_t = 0, 0.0, 0.0
        self.finder, self.waiting = ThreadPoolExecutor(1), None
        self.chaser, self.chased = ThreadPoolExecutor(1), deque()

    def add(self, t, read):
        """read: コマの画像を返す関数。使わないコマは読まない"""
        due, chase = t + 1e-6 >= self.next_t, self.air is not None and self.i % self.every == 0
        self.i, self.t = self.i + 1, t
        if not due and not chase:
            return
        frame = read()
        if frame is None:
            return
        # 縮めると小さなボールはつぶれるので、縮める前のコマからも切り出す
        parts = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in self.parts] if due else []
        if self.less < 1:
            frame = cv2.resize(frame, None, fx=self.less, fy=self.less, interpolation=cv2.INTER_AREA)
        if chase:
            self.chased.append(self.chaser.submit(self._chase, t, frame))
            if len(self.chased) > 30:  # 溜めすぎるとメモリーを使い切る
                self.chased.popleft().result()
        if not due:
            return
        self.next_t = max(self.next_t + 1 / self.fps, t)
        self._collect()
        self.waiting = t, frame, self.finder.submit(self._find, frame, parts)

    def _find(self, frame, parts):
        near, balls = self.detect(frame)
        for part, (x, y, *_) in zip(parts, self.parts):
            k = min(1.0, CLOSE / max(part.shape[:2]))
            small = np.ascontiguousarray(part) if k == 1 else cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            # ボールだけを使う。人は切れ目で分かれたり、二重に見つかったりする
            balls += [(*((v / k + o) * self.less for v, o in zip(b[:4], (x, y, x, y))), b[4]) for b in self.detect(small)[1]]
        return near, together(balls) if parts else balls

    def _chase(self, t, frame):
        k = self.small / self.less
        reduced = frame if k == 1 else cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.air.add(t, reduced)
        self.nets.add(t, reduced)

    def _collect(self):
        """頼んであった検出を待ち、そのコマの記録を足す。"""
        if self.waiting is None:
            return
        (t, frame, found), self.waiting = self.waiting, None
        near, balls = found.result()
        grow = lambda box: (*(v / self.less for v in box[:4]), *box[4:])  # 元の映像の座標に戻す
        boxes = [grow(b) for b in near]
        self.balls.append((t, [grow(b) for b in balls]))
        self.on_boxes(t, boxes)
        self.seen.append((t, boxes, [shirt_color(frame, b) for b in near], [look(frame, b) for b in near],
                          [self.reader.add(jersey.torso(frame, b)) if on_court(foot(self.H, big), self.half) else None for b, big in zip(near, boxes)]))

    def finish(self):
        self._collect()
        for work in self.chased:
            work.result()
        self.finder.shutdown()
        self.chaser.shutdown()
        if self.air:
            self.air.finish()

    def snapshot(self):
        # 撮影中は、別のスレッドが add() で書き足している。先に数えた分だけを使う
        n = len(self.seen)
        seen, balls, blobs = self.seen[:n], self.balls[:n], self.air.found[:] if self.air else None
        read = self.reader.read()
        seen = [(*rest, [None if n is None else read[n] for n in numbers]) for *rest, numbers in seen]
        return seen, balls, blobs, self.nets.copy(), self.H, self.half, self.rims, self.ball, self.small, self.width, self.t


def compile(seen, balls, blobs, nets, H, half, rims, ball_size, small, width, duration):
    """溜めたものから、軌跡・飛球・ボールの位置を求める。"""
    people = [boxes for _, boxes, *_ in seen]
    feet = [[foot(H, b) for b in boxes] for boxes in people]
    flying = []
    if blobs is not None and seen:
        blobs = [(t, x / small, y / small) for t, x, y in blobs]
        flying = flight.flights(blobs, [t for t, *_ in seen], people, feet, rims, ball_size, nets)
    return {"duration": duration, "tracks": build_tracks(seen, H, half), "hoops": rims, "flights": flying,
            "ball": ball.locate(balls, people, feet, width, flying)}


def keep_teams(tracks, before, near=0.7):
    """チームのAとBは解析のたびに決まるので、前の結果と逆なら入れ替える。同じ時刻に同じ場所にいた人どうしを比べる。"""
    votes = 0
    for old in before:
        if old["team"] < 0:
            continue
        for t, x, y, *_ in old["points"][::20]:
            d, team = min(((math.dist(p, (x, y)), k["team"]) for k in tracks if k["team"] >= 0 and (p := ball.position(k, t))), default=(9, None))
            if d <= near:
                votes += 1 if team == old["team"] else -1
    return tracks if votes >= 0 else [{**k, "team": 1 - k["team"]} if k["team"] >= 0 else k for k in tracks]


def derive(result, half):
    """保持・パス・シュート・スクリーン・スタッツは保存せず、手で直した後の軌跡から毎回求める。"""
    if not result:
        return {"possession": None, "shots": [], "screens": [], "attacks": [], "links": [], "stats": None, "lapses": [], "spots": [[], []], "worth": [[], []], "drives": []}
    marks = result.get("marks", {})
    # 人が「シュートではない」とした飛球は、パスとして扱う
    flights = [{**f, "hoop": None} if marks.get(str(f["start"])) == "none" else f for f in result.get("flights", [])]
    found = ball.possession(result.get("ball", []), result["tracks"], flights)
    shooters = found.pop("shooters")
    shots = flight.shots(flights, result["tracks"], marks, HOOPS, shooters, half)
    hidden = result.get("hidden", {})  # 人が「違う」とした候補の時刻
    screens = [s for s in tactics.screens(result["tracks"], found["holds"], shots) if not any(abs(s["t"] - t) <= .5 for t in hidden.get("screen", []))]
    attacks = tactics.attacks(result["tracks"], found, shots, screens)
    if flight.retype(shots, attacks, result.get("types", []), {k["id"]: k["team"] for k in result["tracks"]}, half):  # 点が変わるので数え直す
        attacks = tactics.attacks(result["tracks"], found, shots, screens)
    more = scout.study(result["tracks"], found, shots, screens, attacks, result.get("plays", []), hidden.get("lapse", []), HOOPS, half, result.get("types", []))
    return {"possession": found, "shots": shots, "screens": screens, "attacks": attacks, **more,
            "links": tactics.links(found["moves"]), "stats": tactics.stats(result["tracks"], found, shots, screens, attacks)}


def analyze(path, H, detector="rfdetr", half=False, fps=10.0, progress=lambda x: None, on_boxes=lambda t, boxes: None):
    detect = DETECTORS[detector](path)
    cap = opened(path)
    total, src_fps = max(cap.get(cv2.CAP_PROP_FRAME_COUNT), 1), frame_rate(cap)
    size = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280, cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720
    look = Analyzer(detect, H, half, size, src_fps, fps, on_boxes, close=detector == "rfdetr")
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000  # 可変フレームレート対応
        if look.i and t <= 0:
            t = look.i / src_fps
        look.add(t, lambda: cap.retrieve()[1])
        progress(min(look.i / total, 1))
    cap.release()
    look.finish()
    return {"detector": detector, **compile(*look.snapshot())}
