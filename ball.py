"""ボールの軌道と保持者。

ボールは小さく頻繁に体に隠れるので、弱い候補も含めて受け取り、動かない誤検出を除いてから
時間のつながりが最も良い列を選ぶ。空中のボールは床に投影できないため、位置は画像座標のまま扱う。
"""
import bisect
import math
from collections import Counter

SPEED = 0.8       # 1秒に動ける距離(画面幅に対する比)
MAX_GAP = 1.0     # 秒。これより長く見えなければ軌道を切る
BASE = 0.04       # この信頼度未満の候補は、つなぐほど損になる
REACH = 0.25      # 保持とみなす距離(その人の身長に対する比)


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def drop_static(frames, width, ratio=0.3):
    """同じ場所に出続ける候補(ゴール、床の模様など)を除く。frames: (時刻, [(x1,y1,x2,y2,信頼度)])"""
    cell = width / 128
    grid = lambda b: tuple(round(v / cell) for v in center(b))
    count = Counter()
    for _, balls in frames:
        for g in {grid(b) for b in balls}:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    count[g[0] + dx, g[1] + dy] += 1
    limit = max(ratio * len(frames), 5)
    return [(t, [b for b in balls if count[grid(b)] < limit]) for t, balls in frames]


def discount_shoes(frames, people, keep=0.3):
    """選手の足元にある候補は、靴の誤検出が多いので信頼度を割り引く。"""
    out = []
    for (t, balls), boxes in zip(frames, people):
        kept = []
        for b in balls:
            x, y = center(b)
            shoe = any(x1 - 0.05 * (y2 - y1) <= x <= x2 + 0.05 * (y2 - y1) and y2 - 0.15 * (y2 - y1) <= y <= y2 + 0.06 * (y2 - y1)
                       for x1, y1, x2, y2 in boxes)
            kept.append((*b[:4], b[4] * keep) if shoe else b)
        out.append((t, kept))
    return out


def find_path(frames, width, top=8, base=BASE, far=3.0, slow=0.05, restart=0.3, least=0.15):
    """信頼度の合計が最大になる候補の列を、動的計画法で選ぶ。

    速さに無理のない候補だけをつなぐ。見失って離れた場所から再開することも、restart の損と引き換えに許す。
    """
    nodes = []
    for t, balls in frames:
        for b in sorted(balls, key=lambda b: -b[4])[:top]:
            nodes.append((t, *center(b), b[4]))
    score, prev, fresh = [], [], []
    first, passed, leader = 0, 0, -1  # leader: 現在より前の時刻で最高点の候補
    for i, (t, x, y, conf) in enumerate(nodes):
        while nodes[passed][0] < t:
            if leader < 0 or score[passed] > score[leader]:
                leader = passed
            passed += 1
        while nodes[first][0] < t - MAX_GAP:
            first += 1
        best, link, new = 0.0, -1, True
        if leader >= 0 and score[leader] - restart > best:
            best, link = score[leader] - restart, leader
        for j in range(first, passed):
            dt = t - nodes[j][0]
            d = math.hypot(x - nodes[j][1], y - nodes[j][2]) / width
            if d <= SPEED * dt + 0.01:
                s = score[j] - far * d - slow * dt
                if s > best:
                    best, link, new = s, j, False
        score.append(best + conf - base)
        prev.append(link)
        fresh.append(new)
    path, part, k = [], [], max(range(len(nodes)), key=score.__getitem__, default=-1)
    while k >= 0:
        part.append(nodes[k])
        if fresh[k]:
            if len(part) >= 3 and sum(n[3] - base for n in part) >= least:
                path += part
            part = []
        k = prev[k]
    return path[::-1]


def within_reach(x, y, boxes, limit=REACH):
    """ボールに手が届く人の番号を、近い順に返す。"""
    found = []
    for n, (x1, y1, x2, y2) in enumerate(boxes):
        h = max(y2 - y1, 1)
        d = math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) / h
        if d <= limit:
            # 箱が重なるときは、体の中心に近い人を優先する
            found.append((d + 0.1 * abs(x - (x1 + x2) / 2) / h, n))
    return [n for _, n in sorted(found)]


def locate(frames, people, feet, width, flights=()):
    """結果に保存する形 [時刻, x, y, 信頼度, 手が届く人の足元(m)を近い順に]"""
    at = {t: (boxes, f) for (t, _), boxes, f in zip(frames, people, feet)}
    out, clean = [], []
    for t, balls in discount_shoes(drop_static(frames, width), people):
        for f in flights:  # 飛んでいると分かっている間は、弱い候補より優先する
            if f["start"] - 0.05 <= t <= f["end"] + 0.05:
                _, x, y = min(f["path"], key=lambda p: abs(p[0] - t))
                balls = [(x, y, x, y, 1.0)]
        clean.append((t, balls))
    for t, x, y, conf in find_path(clean, width):
        boxes, f = at[t]
        reach = [[round(float(v), 3) for v in f[n]] for n in within_reach(x, y, boxes)[:3]]
        out.append([round(float(t), 3), round(float(x), 1), round(float(y), 1), round(float(conf), 2), reach])
    return out


def position(k, t, slack=0.35):
    """時刻tの軌跡の位置。slack 秒を超えて見失っている間は None。"""
    p = k["points"]
    if not p[0][0] - slack <= t <= p[-1][0] + slack:
        return None
    i = bisect.bisect_left(p, t, key=lambda q: q[0])
    q = min(p[max(i - 1, 0):i + 1], key=lambda q: abs(q[0] - t))
    return q[1:] if abs(q[0] - t) <= slack else None


def near_tracks(spots, tracks, t):
    """保存した足元の位置に、時刻tでいる選手の番号。軌跡の番号に依存しないので、手修正に追従する。"""
    there = [(p, k["id"]) for k in tracks if k["team"] >= 0 and (p := position(k, t))]
    ids = []
    for spot in spots:
        d, id = min(((math.dist(p, spot), id) for p, id in there), default=(9, None))
        if d <= 1.0:
            ids.append(id)
    return ids


def below(x, y, tracks, t, far=3.0, side=0.8):
    """跳んでいる人の軌跡。足が床を離れると足元は実際より遠くへ投影されるので、軌跡の位置とは1mより離れることがある。

    ずれは映像の奥へ向かうが、カメラの位置は保存していない。同じくらい近い人が他にいるときは決めない。
    """
    there = sorted((math.dist(p, (x, y)), k["id"]) for k in tracks if (p := position(k, t)))
    if there and there[0][0] <= far and (len(there) == 1 or there[1][0] - there[0][0] >= side):
        return [there[0][1]]
    return []


def possession(ball, tracks, flights=(), min_hold=0.3, bridge=1.5, max_pass=2.5):
    """保持区間とパス。飛んでいる間は誰も保持していないとし、放した人と受けた人を手がかりに加える。"""
    players = [k for k in tracks if k["team"] >= 0]
    seen = [(t, reach, False) for t, _, _, _, reach in ball if not any(f["start"] < t < f["end"] for f in flights)]
    seen += [(f[a], f[b], "shot" if a == "start" and f["hoop"] is not None else a) for f in flights for a, b in (("start", "from"), ("end", "to")) if a == "start" or f["hoop"] is None]
    team, runs, shooters = {k["id"]: k["team"] for k in players}, [], {}

    def close(id, spots, t, limit=3.0):
        p = position(next(k for k in players if k["id"] == id), t, 0.8)
        return p and any(math.dist(p, spot) <= limit for spot in spots)

    for t, reach, edge in sorted(seen, key=lambda s: s[0]):
        ids, sure = near_tracks(reach, players, t), bool(edge)
        if edge and runs:
            last = runs[-1][0]
            if edge == "end":  # 競り合いで受けた人が決めにくいときは、投げた人の味方とみなす
                ids.sort(key=lambda id: (id == last, team[id] != team[last]))
            elif edge == "start" and t - runs[-1][2] <= bridge and last not in ids:
                # 投げた人が守る人の陰に隠れていても、直前まで持っていた人が近くにいればその人とする
                if close(last, reach, t):
                    ids = [last]
        if edge == "shot":
            # 跳んだ人は見失いやすく、最も近い軌跡が別人のことがある。直前まで安定して持っていた人を優先する
            steady = next((r for r in reversed(runs) if r[2] - r[1] >= 1.0), None)
            if steady and t - steady[2] <= bridge and close(steady[0], reach, t):
                ids = [steady[0]]
            by = next((f.get("by") for f in flights if f["start"] == t), None) or []
            ids = next((found for s, x, y, *_ in by if (found := near_tracks([(x, y)], players, s))), ids)
            if not ids:
                ids = next((found for s, x, y, *air in by if any(air) and (found := below(x, y, players, s))), [])
            # 後ろの観客が最も近く見えるときや、手を伸ばした守る人と重なっているときは、持っていた側の人が打ったとみなす
            recent = [r for r in runs if r[2] - r[1] >= min_hold and t - r[2] <= bridge]
            had = next((r for r in reversed(recent) if r[2] - r[1] >= 0.5), max(recent, key=lambda r: r[2] - r[1], default=None))
            if had and not ids:
                ids = [had[0]]
            elif had and team[ids[0]] != team[had[0]] and (p := position(next(k for k in players if k["id"] == ids[0]), t, 0.8)) and close(had[0], [p], t, 1.5):
                ids = [had[0]]
            shooters[t] = ids[0] if ids else None
        if not ids:
            continue
        # 密集で一瞬だけ隣の人に移るのを防ぐため、直前の保持者がまだ届くなら優先する
        id = runs[-1][0] if edge not in ("end", "shot") and runs and runs[-1][0] in ids and t - runs[-1][2] <= bridge else ids[0]
        if runs and runs[-1][0] == id and t - runs[-1][2] <= bridge:
            runs[-1][2] = t
            runs[-1][3] |= sure
        else:
            runs.append([id, t, t, sure])
    whole = []
    for r in runs:  # 一瞬だけ隣の人と取り違えて細切れになった保持は、短すぎるとして捨てる前につなぐ
        if len(whole) >= 2 and whole[-2][0] == r[0] and whole[-1][2] - whole[-1][1] < 0.15 and not whole[-1][3] and r[1] - whole[-2][2] <= 0.5:
            whole.pop()
            whole[-1][2:] = r[2], whole[-1][3] or r[3]
        else:
            whole.append(r)
    runs = [r for r in whole if r[2] - r[1] >= min_hold or r[3]]  # 横を通過しただけの人を除く
    # 一瞬だけ相手に渡ってすぐ戻るのは、奪い合いより守る人との重なりであることが多い
    runs = [r for i, r in enumerate(runs) if not (0 < i < len(runs) - 1 and r[2] - r[1] < 1.0
            and team[runs[i - 1][0]] == team[runs[i + 1][0]] != team[r[0]])]
    holds = []
    for id, a, b, _ in runs:
        if holds and holds[-1]["id"] == id and a - holds[-1]["end"] <= bridge:
            holds[-1]["end"] = b
        else:
            holds.append({"id": id, "start": a, "end": b})
    moves = [
        {"t": a["end"], "end": b["start"], "from": a["id"], "to": b["id"], "kind": "pass" if team[a["id"]] == team[b["id"]] else "turnover"}
        for a, b in zip(holds, holds[1:]) if a["id"] != b["id"] and b["start"] - a["end"] <= max_pass
        and not any(f["hoop"] is not None and a["end"] - 0.2 <= f["start"] <= b["start"] for f in flights)  # リバウンドはパスではない
    ]
    return {"holds": holds, "moves": moves, "shooters": shooters}
