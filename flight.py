"""空中のボール(シュートと浮いたパス)。

飛んでいるボールは小さくぶれるため、物体検出ではほとんど見つからない。固定カメラなので、
コマ間の差分で動く小さな塊を拾い、重力に合う放物線でつながるものだけをボールとみなす。
"""
import math
from collections import deque

import cv2
import numpy as np

import ball

BALL = 0.24        # ボールの直径(m)
SPAN = 0.15        # 秒。前後これだけ離れたコマと比べる
GAP = 0.25         # 秒。体やゴールに隠れて途切れてもつなぐ時間
NEAR_RIM = 1.2     # m。リングからこの距離で飛行が終わればシュートとみなす
THREE, CORNER = 6.75, 6.6  # 3ポイントラインの半径と、コーナーでの中心線からの距離(FIBA)


class Blobs:
    """動く小さな塊を [時刻, x, y] で集める。size: リング付近でのボールの直径(px)"""

    def __init__(self, size, fps):
        self.size, self.k = size, max(round(SPAN * fps), 1)
        self.buffer, self.found = deque(maxlen=2 * self.k + 1), []

    def add(self, t, frame):
        self.buffer.append((t, frame))
        if len(self.buffer) == self.buffer.maxlen:
            self._scan(self.k, -1)

    def finish(self):
        for i in range(self.k + 1, len(self.buffer) - 1):
            self._scan(i, -1)
        return self.found

    def _scan(self, i, after):
        # 前とも後とも違う場所だけを残すと、動いた跡ではなく今の位置だけになる
        t, now = self.buffer[i]
        d = cv2.min(cv2.absdiff(now, self.buffer[i - self.k][1]), cv2.absdiff(now, self.buffer[after][1]))
        d = cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2])
        mask = cv2.morphologyEx((d > 22).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        s = self.size
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
            if area >= .25 * s * s and max(w, h) <= 4 * s and min(w, h) >= .4 * s and area >= .4 * w * h:
                self.found.append((t, float(x), float(y)))


def outside_people(blobs, times, people, hoops=()):
    """手足の動きを除くため、人の箱に入る塊を捨てる。ゴールを人と誤検出した箱(リングを含む箱)は使わない。"""
    people = [[b for b in boxes if not any(b[0] - 2 * r <= x <= b[2] + 2 * r and b[1] <= y <= b[3] for x, y, r, _ in hoops)] for boxes in people]
    times, out = np.array(times), []
    for t, x, y in blobs:
        boxes = people[int(np.abs(times - t).argmin())]
        if not any(x1 - 4 <= x <= x2 + 4 and y1 <= y <= y2 + 4 for x1, y1, x2, y2 in boxes):
            out.append((t, x, y))
    return out


def fit(points, origin):
    p = np.array(points)
    t = p[:, 0] - origin
    return np.polyfit(t, p[:, 1], 1), np.polyfit(t, p[:, 2], 2 if len(p) >= 4 else 1)


def at(curve, t):
    return float(np.polyval(curve[0], t)), float(np.polyval(curve[1], t))


def gravity(curve, meter):
    """縦の加速度が、リング付近での重力の何倍か。"""
    return 2 * curve[1][0] / (9.8 * meter)


def pieces(chain, size):
    """リング上で跳ねる動きなどが続いていても、1本の放物線で表せる区間ごとに分ける。"""
    i = 0
    while i + 5 <= len(chain):
        best = None
        for j in range(i + 5, len(chain) + 1):
            a = chain[i:j]
            curve = fit(a, a[0][0])
            miss = [math.dist(at(curve, t - a[0][0]), (x, y)) for t, x, y in a]
            if np.mean(miss) > .5 * size:
                break
            if np.mean(miss[-3:]) <= .6 * size and a[-1][0] - a[0][0] >= .2 and .4 <= gravity(curve, size / BALL) <= 2.5:
                best = j
        if best:
            yield chain[i:best]
            i = best - 1
        else:
            i += 1


def arcs(blobs, size):
    """(放物線に乗る塊の列, 曲線, その先が見えなくなったか)。跳ね返りやリングで向きが変わると、そこで切れる。"""
    meter, active, done = size / BALL, [], []
    for t, x, y in blobs:
        for a in [a for a in active if t - a[-1][0] > GAP]:
            active.remove(a)
            done.append(a)
        best = None
        for a in active:
            dt = t - a[-1][0]
            if dt <= 0:
                continue
            if len(a) < 3:
                d, limit = math.hypot(x - a[-1][1], y - a[-1][2]), 15 * meter * dt + size  # 秒速15mまで
                if len(a) == 2:
                    px, py = at(fit(a, t), 0)
                    d, limit = math.hypot(x - px, y - py), 1.5 * size
            else:
                px, py = at(fit(a[-10:], t), 0)
                d, limit = math.hypot(x - px, y - py), size * (1 + 4 * dt)
            if d <= limit and (best is None or (-len(a), d) < best[0]):
                best = (-len(a), d), a
        if best:
            best[1].append((t, x, y))
        else:
            active.append([(t, x, y)])
    out = []
    for chain in done + active:
        for a in pieces(chain, size):
            curve = fit(a, a[0][0])
            length = math.hypot(a[-1][1] - a[0][1], max(p[2] for p in a) - min(p[2] for p in a))
            if length >= .8 * meter:
                out.append((a, curve, chain[-1][0] - a[-1][0] < .1))
    # ボールは1つなので、同じ時間に重なるもの(影や腕の動き)は、長く追えた方だけを残す
    kept = []
    for o in sorted(out, key=lambda o: -len(o[0])):
        t0, t1 = o[0][0][0], o[0][-1][0]
        if all(min(t1, k[0][-1][0]) - max(t0, k[0][0][0]) < .5 * (t1 - t0) for k in kept):
            kept.append(o)
    return sorted(kept, key=lambda o: o[0][0][0])


def reach(x, y, boxes, feet):
    return [[round(float(v), 3) for v in feet[n]] for n in ball.within_reach(x, y, boxes, .5)[:3]]


def release(start, x, y, times, people, feet, meter):
    """放した人の候補 [時刻, 足元x, 足元y] を、確からしい順に。

    ボールは打った人の伸ばした腕の先にあるので、箱の上端に最も近い人とする。
    守る人は並んで跳んでも少し遠い。片方が隠れるコマがあるため、前後の数コマで比べる。
    """
    found = []
    for t, boxes, spots in zip(times, people, feet):
        if start - .2 <= t <= start + .1:
            found += [(math.hypot(max(b[0] - x, 0, x - b[2]), y - b[1]), t, p) for b, p in zip(boxes, spots)]
    return [[round(float(v), 3) for v in (t, *p)] for d, t, p in sorted(found, key=lambda f: f[0]) if d <= .6 * meter][:5]


def dropped(blobs, end, rim, meter):
    """リングの真下へ、ネットを抜けて落ちるボールが見えたか。"""
    x0, y0 = rim[:2]
    line = []
    for t, x, y in blobs:
        if not end - .3 <= t <= end + 1.6 or abs(x - x0) > .45 * meter or not .3 * meter <= y - y0 <= 2.2 * meter:
            continue
        if line and (t - line[-1][0] > .12 or not 0 < y - line[-1][2] <= .3 * meter):
            line = []
        line.append((t, x, y))
        fall = line[-1][2] - line[0][2]
        if len(line) >= 3 and line[0][2] - y0 <= .9 * meter and fall >= .15 * meter and abs(line[-1][1] - line[0][1]) <= .35 * fall:
            return True
    return False


def bounced(shot, later, rim, meter):
    """リングから外へ弾んだボールが見えたか。落ちるのが見えないだけでは、体に隠れた成功と区別できない。"""
    for f in later:
        (_, x0, y0), (_, x1, y1) = f["path"][0], f["path"][-1]
        if -.1 <= f["start"] - shot["end"] <= 1.6 and math.dist((x0, y0), rim[:2]) <= NEAR_RIM * meter:
            return math.dist((x1, y1), rim[:2]) >= .6 * meter and abs(x1 - rim[0]) > .35 * meter
    return False


def flights(blobs, times, people, feet, hoops, size):
    """保存する形。from/to は、放した時と受けた時に手が届く人の足元(m)。hoop はシュートのとき何番のリングか。"""
    meter, out = size / BALL, []
    frame = lambda t: int(np.abs(np.array(times) - t).argmin())
    blobs = outside_people(blobs, times, people, hoops)
    for a, curve, lost in arcs(blobs, size):
        start, end = a[0][0], a[-1][0]
        i, j = frame(start), frame(end)
        begin, hoop = reach(*a[0][1:], people[i], feet[i]), None
        for hx, hy, _, n in hoops:
            # リング付近は見失いやすいので、途切れたときだけ少し先まで延ばす。通り過ぎるパスは終点が遠くなる
            tail = [at(curve, s) for s in np.arange(end - start - .1, end - start + (.4 if lost else .01), .02)]
            # リングより低い所へ来るのは、ゴール下へのパス
            tail = min((math.dist(p, (hx, hy)) for p in tail if p[1] <= hy + .2 * meter), default=math.inf)
            if begin and tail <= NEAR_RIM * meter:
                hoop = n
        last = next((f for f in reversed(out) if f["hoop"] is not None), None)
        if hoop is not None and last and start - last["end"] <= 1.5 and math.dist(a[0][1:], next(h for h in hoops if h[3] == hoop)[:2]) <= NEAR_RIM * meter:
            hoop = None  # リングで跳ねたボールは、新しいシュートではない
        out.append({"start": round(float(start), 3), "end": round(float(end), 3), "hoop": hoop, "from": begin,
                    "to": reach(*a[-1][1:], people[j], feet[j]),
                    "path": [[round(float(v), r) for v, r in zip(p, (3, 1, 1))] for p in a]})
    for i, f in enumerate(out):
        rim = next((h for h in hoops if h[3] == f["hoop"]), None)
        if rim:
            f["by"] = release(f["start"], *f["path"][0][1:], times, people, feet, meter)
            # リングで弾み、上から落ちてきたボールはネットを通っていない
            over = {(p[0], p[1]) for g in out[i + 1:] if g["path"][0][2] < rim[1] + .3 * meter for p in g["path"]}
            below = [b for b in blobs if (round(float(b[0]), 3), round(float(b[1]), 1)) not in over]
            f["guess"] = "made" if dropped(below, f["end"], rim, meter) else "miss" if bounced(f, out[i + 1:], rim, meter) else None
    return out


def shots(flights, tracks, marks, spots, shooters, half=False):
    """シュート一覧。打った人(shooters)は ball.possession が軌跡から毎回求めるので、番号の手修正に追従する。

    half: 3x3。ラインの内側が1点、外側が2点になる。spots: リングの真下の位置(m)。marks: 人が付けた結果 {時刻: made / miss / none}
    """
    out = []
    for f in flights:
        mark = marks.get(str(f["start"]))
        if f["hoop"] is None or mark == "none":
            continue
        id = shooters.get(f["start"])
        x, y = f["from"][0]
        if id is not None:
            # 跳ぶと足元の投影が奥へずれるので、踏み切る前の位置を使う
            k = next(k for k in tracks if k["id"] == id)
            before = [p[1:] for p in k["points"] if f["start"] - .6 <= p[0] <= f["start"] - .2]
            if before:
                x, y = np.median(before, axis=0).tolist()
        hx, hy = spots[f["hoop"]]
        d = math.dist((x, y), (hx, hy))
        # ラインまでの距離(m)。正なら外側。ゴール横ではラインがまっすぐになる
        edge = abs(y - hy) - CORNER if abs(x - hx) < 1.415 or (x < hx) == (hx < 14) else d - THREE
        deep = edge > 0
        out.append({"t": f["start"], "end": f["end"], "id": id, "x": round(x, 2), "y": round(y, 2), "distance": round(d, 1),
                    "points": (3 if deep else 2) - half, "close": abs(edge) <= .5, "mark": mark, "guess": f.get("guess")})
    return out
