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
SHAKEN, STILL = 0.2, 0.15  # 秒。ネットがこれ以上揺れたら成功、これ以下なら失敗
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
        moved = cv2.bitwise_not(cv2.inRange(d, (0, 0, 0), (22, 22, 22)))  # どれかの色が22より大きく変わった所
        mask = cv2.morphologyEx(moved, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        s = self.size
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
            if area >= .25 * s * s and max(w, h) <= 4 * s and min(w, h) >= .4 * s and area >= .4 * w * h:
                self.found.append((t, float(x), float(y)))


class Nets:
    """リングごとに、ネットの部分の小さな画像を残す。ボールが通るとネットが揺れるので、ボールを見失っても成否が分かる。"""

    def __init__(self, hoops, scale):
        self.times, self.views = [], {n: [] for *_, n in hoops}
        self.boxes = {n: [max(int(v * scale), 0) for v in (y + .3 * r, y + 2.3 * r + 1 / scale, x - 1.3 * r, x + 1.3 * r + 1 / scale)] for x, y, r, n in hoops}

    def add(self, t, frame):
        self.times.append(t)
        for n, (top, bottom, left, right) in self.boxes.items():
            self.views[n].append(frame[top:bottom, left:right].copy())

    def copy(self):
        """書き足している途中でも、時刻と画像の数がそろった写しを返す。"""
        out = Nets([], 1)
        n = min([len(v) for v in self.views.values()], default=0)
        out.times, out.views = self.times[:n], {k: v[:n] for k, v in self.views.items()}
        return out

    def shaken(self, n, start, end, limit):
        """打つ前と比べてネットの見え方が変わっていた秒数。映像が途中で終わり、まだ決められなければ None。"""
        t = np.array(self.times)
        before, after = np.flatnonzero((t >= start - 1) & (t <= start + .2)), np.flatnonzero((t >= end - .3) & (t <= limit))
        if len(before) < 5 or len(after) < 5 or not self.views[n][0].size:
            return None
        still = np.median([self.views[n][i] for i in before], axis=0)
        changed = [(np.abs(self.views[n][i] - still).max(-1) > 30).mean() >= .1 for i in after]
        seconds = sum(changed) * (t[after[-1]] - t[after[0]]) / (len(after) - 1)
        return seconds if t[-1] >= limit or seconds >= SHAKEN else None


def outcome(shot, later, blobs, rim, meter, nets):
    """成否の推定。ネットの揺れを最も信用し、どちらとも言えなければ None。"""
    again = next((f["start"] for f in later if f["hoop"] == rim[3]), math.inf)
    shaken = nets.shaken(rim[3], shot["start"], shot["end"], min(shot["end"] + 2.0, again)) if nets else None
    if shaken is not None and shaken >= SHAKEN:
        return "made"
    # リングで弾み、上から落ちてきたボールはネットを通っていない
    over = {(p[0], p[1]) for g in later if g["path"][0][2] < rim[1] + .3 * meter for p in g["path"]}
    if dropped([b for b in blobs if (round(float(b[0]), 3), round(float(b[1]), 1)) not in over], shot["end"], rim, meter):
        return "made" if shaken is None or shaken > STILL else None
    return "miss" if bounced(shot, later, rim, meter) or (shaken is not None and shaken <= STILL) else None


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
    """放した人の候補 [時刻, 足元x, 足元y, 跳んでいるか] を、確からしい順に。

    ボールは打った人の伸ばした腕の先にあるので、箱の上端に最も近い人とする。
    守る人は並んで跳んでも少し遠い。片方が隠れるコマがあるため、前後の数コマで比べる。
    """
    found = []
    for t, boxes, spots in zip(times, people, feet):
        if start - .2 <= t <= start + .1:
            found += [(math.hypot(max(b[0] - x, 0, x - b[2]), y - b[1]), t, p, b) for b, p in zip(boxes, spots)]
    found = sorted((f for f in found if f[0] <= .6 * meter), key=lambda f: f[0])[:5]
    return [[*(round(float(v), 3) for v in (t, *p)), jumped(t, b, times, people)] for _, t, p, b in found]


def jumped(t, box, times, people):
    """0.4〜0.6秒前に、同じ所に人の箱がなければ、動いてきて跳んだ人とみなす。立っている観客や審判と区別する。"""
    before = [boxes for s, boxes in zip(times, people) if t - .6 <= s <= t - .4]
    return bool(before) and all(overlap(box, b) < .3 for boxes in before for b in boxes)


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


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


def close_shots(out, blobs, rim, meter, people, feet, frame):
    """ゴール下のシュートは弧が短く、放物線では拾えないことがある。直前のシュートのこぼれ球でないのに、ボールがリングの脇に上がっていればシュートとする。"""
    groups = []
    for t, x, y in blobs:
        if abs(x - rim[0]) < .9 * meter and -1.3 * meter < y - rim[1] < .3 * meter:
            if groups and t - groups[-1][-1][0] < .5:
                groups[-1].append((t, x, y))
            else:
                groups.append([(t, x, y)])
    for g in groups:
        (t, x, y), end = g[0], min(g[-1][0], g[0][0] + .6)
        if len(g) < 4 or min(p[2] for p in g) > rim[1] + .2 * meter or any(f["hoop"] is not None and f["start"] - .3 <= g[len(g) // 2][0] <= f["end"] + 2.5 for f in out):
            continue
        same = next((f for f in out if f["start"] - .15 <= t <= f["end"] and f["from"] and t - f["start"] <= .8), None)
        if same:
            if abs(same["path"][0][1] - rim[0]) <= 1.5 * meter:
                same["hoop"] = rim[3]
            continue
        if abs(g[-1][1] - x) > 1.2 * meter:
            continue  # 前を横切るパス
        # 打った人は、直前にボールの下にいた人から選ぶ
        n = frame(t - .3)
        below = sorted((math.dist((x, y), ((b[0] + b[2]) / 2, b[1])), i) for i, b in enumerate(people[n]))
        begin = [[round(float(v), 3) for v in feet[n][i]] for d, i in below[:3] if d <= 2.5 * meter]
        if begin:
            out.append({"start": round(float(t), 3), "end": round(float(end), 3), "hoop": rim[3], "from": begin, "to": [],
                        "path": [[round(float(v), r) for v, r in zip(p, (3, 1, 1))] for p in g if p[0] <= end]})


def falls_past(path, rim, meter):
    """リングに触れず、すぐ横を上から落ちたか(エアボール)。"""
    if min(p[2] for p in path) > rim[1] - .3 * meter:
        return False
    return any(a[2] < rim[1] <= b[2] and abs((a[1] + b[1]) / 2 - rim[0]) <= .8 * meter for a, b in zip(path, path[1:]))


def flights(blobs, times, people, feet, hoops, size, nets=None):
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
            # リングの上で放物線が2つに分かれることもあるので、上から落ちてくる途中なら、見えていても延ばす
            falling = a[-1][2] < hy and np.polyval(np.polyder(curve[1]), end - start) > 0
            tail = [at(curve, s) for s in np.arange(end - start - .1, end - start + (.4 if lost or falling else .01), .02)]
            # リングより低い所へ来るのは、ゴール下へのパス
            tail = min((math.dist(p, (hx, hy)) for p in tail if p[1] <= hy + .2 * meter), default=math.inf)
            if begin and (tail <= NEAR_RIM * meter or falls_past(a, (hx, hy), meter)):
                hoop = n
        last = next((f for f in reversed(out) if f["hoop"] is not None), None)
        if hoop is not None and last and start - last["end"] <= 1.5 and math.dist(a[0][1:], next(h for h in hoops if h[3] == hoop)[:2]) <= NEAR_RIM * meter:
            hoop = None  # リングで跳ねたボールは、新しいシュートではない
        out.append({"start": round(float(start), 3), "end": round(float(end), 3), "hoop": hoop, "from": begin,
                    "to": reach(*a[-1][1:], people[j], feet[j]),
                    "path": [[round(float(v), r) for v, r in zip(p, (3, 1, 1))] for p in a]})
    for h in hoops:
        close_shots(out, blobs, h, meter, people, feet, frame)
    out.sort(key=lambda f: f["start"])
    for i, f in enumerate(out):
        rim = next((h for h in hoops if h[3] == f["hoop"]), None)
        if rim:
            f["by"] = release(f["start"], *f["path"][0][1:], times, people, feet, meter)
            f["guess"] = outcome(f, out[i + 1:], blobs, rim, meter, nets)
    return out


LINE = 5.8       # m。エンドラインからフリースローラインまで


def free_throw(track, t, hoop, tracks):
    """フリースローか。ラインの中央で2秒ほとんど動かず、相手が離れているところから打ったもの。

    屋外2試合では、フリースロー4本の動いた幅は0.15m以内、同じくらいの距離のほかのシュートは1.7m以上だった。
    """
    still = [p for p in track["points"] if t - 2.3 <= p[0] <= t - .3]
    if len(still) < 10 or still[-1][0] - still[0][0] < 1.5:
        return False
    x, y = np.median([p[1:3] for p in still], axis=0)
    line = LINE if hoop[0] < 14 else 28 - LINE
    if abs(x - line) > .8 or abs(y - hoop[1]) > .8 or max(math.dist(p[1:3], (x, y)) for p in still) > .5:
        return False
    return all(math.dist(p[1:3], (x, y)) > 1.8 for k in tracks if k["team"] == 1 - track["team"] for p in k["points"] if t - .5 <= p[0] <= t - .1)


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
        free = False
        if id is not None:
            # 跳ぶと足元の投影が奥へずれるので、踏み切る前の位置を使う
            k = next(k for k in tracks if k["id"] == id)
            free = free_throw(k, f["start"], spots[f["hoop"]], tracks)
            before = [p[1:] for p in k["points"] if f["start"] - .6 <= p[0] <= f["start"] - .2]
            if before:
                x, y = np.median(before, axis=0).tolist()
        hx, hy = spots[f["hoop"]]
        d = math.dist((x, y), (hx, hy))
        # ラインまでの距離(m)。正なら外側。ゴール横ではラインがまっすぐになる
        edge = abs(y - hy) - CORNER if abs(x - hx) < 1.415 or (x < hx) == (hx < 14) else d - THREE
        deep = edge > 0 and not free
        out.append({"t": f["start"], "end": f["end"], "id": id, "x": round(x, 2), "y": round(y, 2), "distance": round(d, 1),
                    "points": 1 if free else (3 if deep else 2) - half, "free": free, "far": deep, "close": abs(edge) <= .5 and not free, "mark": mark, "guess": f.get("guess")})
    return out


def retype(shots, attacks, types, team, half):
    """人が攻撃の種類を直したとき、最後のシュートをフリースローにする、またはフリースローでなくす。変えたら True。team: {選手の番号: チーム}"""
    changed = False
    for a in attacks:
        said = next((f["type"] for f in reversed(types) if a["t"] <= f["t"] <= a["end"]), None)
        own = [s for s in shots if a["t"] - .01 <= s["t"] <= a["end"] + .01 and team.get(s["id"], a["team"]) == a["team"]]
        if said is None or not own or own[-1]["free"] == (said == "フリースロー"):
            continue
        s, changed = own[-1], True
        s["free"] = said == "フリースロー"
        s["far"], s["close"] = s["far"] and not s["free"], False
        s["points"] = 1 if s["free"] else (3 if s["far"] else 2) - half
    return changed
