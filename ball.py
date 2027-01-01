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
NEARBY = 0.6      # ここまでの人は、持っていた可能性があるとして残す(単位は下と同じ)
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


def distances(x, y, boxes, limit):
    """ボールに近い人の [(離れ具合(その人の身長に対する比), 番号)] を近い順に返す。"""
    found = []
    for n, (x1, y1, x2, y2) in enumerate(boxes):
        h = max(y2 - y1, 1)
        d = math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) / h
        if d <= limit:
            # 箱が重なるときは、体の中心に近い人を優先する
            found.append((d + 0.1 * abs(x - (x1 + x2) / 2) / h, n))
    return sorted(found)


def within_reach(x, y, boxes, limit=REACH):
    """ボールに手が届く人の番号を、近い順に返す。"""
    return [n for _, n in distances(x, y, boxes, limit)]


def locate(frames, people, feet, width, flights=()):
    """結果に保存する形 [時刻, x, y, 信頼度, 近くの人の [足元(m), 離れ具合] を近い順に]"""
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
        reach = [[round(float(v), 3) for v in (*f[n], d)] for d, n in distances(x, y, boxes, NEARBY)[:4]]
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


def shooters_of(ball, tracks, flights, min_hold=0.3, bridge=1.5):
    """シュートを打った人 {放した時刻: 番号}。その時点までに持っていた人を手がかりにする。"""
    players = [k for k in tracks if k["team"] >= 0]
    seen = [(t, [s[:2] for s in reach if len(s) < 3 or s[2] <= REACH], False) for t, _, _, _, reach in ball if not any(f["start"] < t < f["end"] for f in flights)]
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
    return shooters


# 保持者を決めるときの損の重さ。見え方が食い違うほど、また持ち主が変わるほど大きい
FAR, AWAY, FREE = 2.0, 4.0, 0.7      # 1秒あたり: 近くにいない人が持つ / 離れ具合に対する比 / 手元にあるのに誰も持っていない
TAKE, MATE, STEAL, TURN = 0.15, 0.3, 0.5, 0.35  # 1回ごと: 拾う / 味方へ / 相手へ / 誰も持たない間に相手へ
LET_GO, CATCH, SHOOT, FLYING = 0.3, 0.4, 1.0, 5.0  # 飛び始めに近くにいない / 受けた所にいない / 打った人と違う / シュートの直後
WEAK, CLEAR = 0.3, 0.2  # ボールの信頼度が CLEAR より低いコマは、重さを WEAK まで減らす
LOOSE = 4.0       # 秒。シュートのあと、どちらの側が取っても同じ重さとする長さ


def _nearby(reach, players, t):
    """{番号: 離れ具合}。選手でない人(審判など)は None にまとめる。古い保存データには離れ具合がない。"""
    there, out = [(p, k["id"]) for k in players if (p := position(k, t))], {}
    for n, (x, y, *d) in enumerate(reach):
        d = d[0] if d else 0.05 * n
        gap, id = min(((math.dist(p, (x, y)), id) for p, id in there), default=(9, None))
        id = id if gap <= 1.0 else None
        out[id] = min(d, out.get(id, 9))
    return out


def _carriers(ball, players, flights, shooters, bridge, min_hold):
    """持っていた区間 [[番号, 開始, 終了]]。

    1コマごとに近い人を選ぶと、守る人や審判と重なるたびに移ってしまう。「誰かが持つ」「誰も持たない」を
    状態として、試合全体で食い違いが最も少ない並びを求める(ビタビ法)。
    """
    if not players:
        return []
    SEEN, END, START, GONE, RIM = 0, 1, 2, 3, 4
    # (時刻, 種類, 近くの人, ボールの信頼度かシュートかどうか)
    events = [(t, SEEN, _nearby(reach, players, t), conf) for t, _, _, conf, reach in ball if not any(f["start"] < t < f["end"] for f in flights)]
    rims = [f["end"] for f in flights if f["hoop"] is not None]
    for f in flights:
        a, b, shot = f["start"], f["end"], f["hoop"] is not None
        # リングで跳ねて飛び始めたボールは、近くの人が投げたものではない
        thrown = shot or not any(0 <= a - t <= 0.15 for t in rims)
        events += [(a, START, _nearby(f["from"], players, a) if thrown else {}, shot), (a, GONE, {}, shot)]
        events.append((b, RIM, {}, True) if shot else (b, END, _nearby(f["to"], players, b), False))
    events.sort(key=lambda e: (e[0], {END: 0, RIM: 0, SEEN: 1}.get(e[1], e[1])))

    team = {k["id"]: k["team"] for k in players}
    nobody = {0: "nobody 0", 1: "nobody 1"}  # 誰も持っていない。最後に持っていた側を覚えておく
    cost = {s: 0.0 for s in (*team, *nobody.values())}
    came, last, shot_at = [], None, -math.inf
    for t, kind, near, info in events:
        dt, last = min(t - last, 0.2) if last is not None else 0.1, t
        loose = t - shot_at <= LOOSE
        best = [min(((cost[i], i) for i in team if team[i] == s), default=(math.inf, None), key=lambda c: c[0]) for s in (0, 1)]
        new, back = {}, {}
        for side, s in nobody.items():
            new[s], back[s] = min((cost[s], s), best[side], key=lambda c: c[0])
        for id, side in team.items():
            new[id], back[id] = min(
                (cost[id], id),
                (cost[nobody[side]] + TAKE, nobody[side]), (cost[nobody[1 - side]] + (TAKE if loose else TURN), nobody[1 - side]),
                (best[side][0] + MATE, best[side][1]), (best[1 - side][0] + (MATE if loose else STEAL), best[1 - side][1]), key=lambda c: c[0])
        mine = {id: d for id, d in near.items() if id is not None}
        if kind == SEEN:
            least = min(mine.values(), default=9)
            held = least <= REACH and least <= near.get(None, 9) + 0.05
            for s in new:
                new[s] += dt * max(WEAK, min(info / CLEAR, 1)) * (min(AWAY * mine[s], FAR) if s in mine else FAR if s in team else FREE if held else 0)
        elif kind == START and info:
            shot_at, by = t, shooters.get(t)
            for s in new:
                new[s] += SHOOT if by is not None and s != by else 0
        elif kind == START and mine:
            for s in new:
                new[s] += 0 if s in mine else LET_GO if s in team else LET_GO / 2
        elif kind == END and mine:
            first = min(mine, key=mine.get)
            for s in new:
                new[s] += 0 if s == first else CATCH / 2 if s in mine else CATCH
        elif kind == GONE:
            for id in team:
                new[id] += FLYING
        low = min(new.values())
        cost = {s: c - low for s, c in new.items()}
        came.append(back)

    s, path = min(cost, key=cost.get), []
    for back in reversed(came):
        path.append(s)
        s = back[s]
    runs, cut = [], True
    for (t, kind, near, info), s in zip(events, reversed(path)):
        cut |= kind == GONE and info
        if s not in team or near.get(s, 9) > (REACH if kind == SEEN else NEARBY):
            continue
        if runs and runs[-1][0] == s and t - runs[-1][2] <= bridge and not cut:
            runs[-1][2] = t
        else:
            runs.append([s, t, t])
        cut = False
    # 横を通過しただけの人を除く。短くても、飛び始めや受けた所なら残す
    edges = [f[k] for f in flights for k in ("start", "end")]
    return [r for r in runs if r[2] - r[1] >= min_hold or any(r[1] - 0.15 <= e <= r[2] + 0.15 for e in edges)]


def possession(ball, tracks, flights=(), wide=None, min_hold=0.3, bridge=1.5, max_pass=2.5):
    """保持区間とパス。飛んでいる間は誰も保持していないとし、放した人と受けた人を手がかりに加える。

    wide: 打った人を決めるのに使うボールの軌跡。なければ ball と同じ
    """
    players = [k for k in tracks if k["team"] >= 0]
    team = {k["id"]: k["team"] for k in players}
    shooters = shooters_of(wide or ball, tracks, flights, min_hold, bridge)
    runs = _carriers(ball, players, flights, shooters, bridge, min_hold)
    holds = []
    for id, a, b in runs:
        if holds and holds[-1]["id"] == id and a - holds[-1]["end"] <= bridge and not any(f["hoop"] is not None and holds[-1]["end"] <= f["start"] <= a for f in flights):
            holds[-1]["end"] = b
        else:
            holds.append({"id": id, "start": a, "end": b})
    moves = [
        {"t": a["end"], "end": b["start"], "from": a["id"], "to": b["id"], "kind": "pass" if team[a["id"]] == team[b["id"]] else "turnover"}
        for a, b in zip(holds, holds[1:]) if a["id"] != b["id"] and b["start"] - a["end"] <= max_pass
        and not any(f["hoop"] is not None and a["end"] - 0.2 <= f["start"] <= b["start"] for f in flights)  # リバウンドはパスではない
    ]
    return {"holds": holds, "moves": moves, "shooters": shooters}
