"""プレーの種類、守備のずれ、攻撃の有効な場所、似た攻撃探し。

tactics.py と同じく保存せず、軌跡・保持者・シュートから毎回求める。どれも位置だけからの推定で、体の向きや声は分からない。
"""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from tactics import STEP, Path, result, split

MOVED = 1.5      # m。スクリーナーがこれだけゴールに近づけばロール、離れればポップ
AFTER = 2.0      # 秒。スクリーンのあと、動きを見る時間
RETURN = 4.0     # 秒。ギブ&ゴーで、出してから受け直すまで
NEAR = 1.3       # m。受け渡しがこれより近ければハンドオフ
DRIVEN = 3.0     # m。続けてゴールへこれだけ近づけばドライブ
RANGE = 7.5      # m。ゴールからこの距離までを、打てる場所とみなす
FREE = 3.0       # m。相手がこれより遠ければフリー
HELP = 0.4       # ボールから1m離れるごとに、これだけ(m)離れて守ってもよい。パスが飛ぶ間に詰められる
CLEAR = 6.3      # m。3x3で、奪ったボールを外へ出したとみなすゴールからの距離。ラインは6.75m
LANE = 1.0       # m。ゴールまでの道から、守る人がこれより離れていれば空いている
CLOSE = 1.5      # m。ボールに寄っているとみなす間隔
LASTS = {"open": 1.0, "lane": 0.5, "double": 0.7}  # 秒。これより短いずれは出さない
OPEN = 1.8       # m。打つ時に相手がこれより遠ければ、フリーのシュート
ALIKE = 3.0      # m。全員の位置のずれの平均がこれより大きければ、似た攻撃としない
SPAN, TICK = 8.0, 0.5  # 秒。似た攻撃を比べる長さと刻み


def goal(attack, shots, paths, hoops, half):
    """その攻撃が狙うリング。全面では、打った場所か、終わりごろにいた側で決める。"""
    if half:
        return hoops[0]
    xs = [s["x"] for s in shots if attack["t"] <= s["t"] <= attack["end"] + .5]
    if not xs:
        xs = [p[0] for t in np.arange(max(attack["t"], attack["end"] - 3), attack["end"] + .01, .5) for k in paths.values() if k.team == attack["team"] and (p := k.at(t))]
    return hoops[0] if not xs or np.mean(xs) < 14 else hoops[1]


def after_screen(screen, paths, hoop, moves, shots):
    """スクリーンのあと: スクリーナーの動き(roll / pop)、守る人が入れ替わったか、その先の結果。"""
    by, user = paths.get(screen["by"]), paths.get(screen["for"])
    used, kind, switch = screen["end"], None, False
    start = by and by.at(used)
    if start:
        far = math.dist(start, hoop)
        ends = [math.dist(p, hoop) for n in range(1, round(AFTER / STEP) + 1) if (p := by.at(used + n * STEP))]
        if ends and far - min(ends) >= MOVED:
            kind = "roll"
        elif ends and max(ends) - far >= MOVED:
            kind = "pop"
    spot = user and user.at(used + 1.0)
    if spot:
        gap, id = min(((math.dist(p, spot), k.id) for k in paths.values() if k.team != user.team and (p := k.at(used + 1.0))), default=(math.inf, None))
        switch = gap <= 2.0 and id != screen["on"]
    shot = next((s for s in shots if 0 <= s["t"] - used <= 4.0), None)
    given = next((m for m in moves if m["kind"] == "pass" and m["from"] == screen["for"] and -.3 <= m["t"] - used <= 3.0), None)
    then = "self" if shot and shot["id"] == screen["for"] else "mate" if given and given["to"] == screen["by"] else "other" if given else None
    return {"kind": kind, "switch": switch, "then": then}


def plays(attack, screens, possession, shots, paths, hoop):
    """攻撃で使われた動きの種類。"""
    inside = lambda t: attack["t"] - .3 <= t <= attack["end"] + .3
    own = lambda id: id in paths and paths[id].team == attack["team"]
    moves = [m for m in possession["moves"] if m["kind"] == "pass" and own(m["from"]) and inside(m["t"])]
    found = []
    for s in screens:
        if own(s["by"]) and inside(s["t"]):
            found.append({"roll": "ピック&ロール", "pop": "ピック&ポップ", None: "スクリーン"}[s["kind"]])
    for a in moves:
        p, q = paths[a["from"]].at(a["t"]), paths[a["to"]].at(a["end"])
        if p and q and math.dist(p, q) <= NEAR and a["end"] - a["t"] <= .6:
            found.append("ハンドオフ")
        back = next((b for b in moves if b["to"] == a["from"] and b["from"] == a["to"] and 0 < b["end"] - a["t"] <= RETURN), None)
        if back and p and (r := paths[a["from"]].at(back["end"])) and math.dist(p, hoop) - math.dist(r, hoop) >= 2.0:
            found.append("ギブ&ゴー")
    for h in possession["holds"]:
        if own(h["id"]) and inside(h["start"]):
            away = [math.dist(p, hoop) for n in range(round((h["end"] - h["start"]) / STEP) + 1) if (p := paths[h["id"]].at(h["start"] + n * STEP))]
            # 2秒のあいだに続けて近づいた距離
            if any(away[i] - min(away[i:i + 20]) >= DRIVEN for i in range(len(away))) and min(away) <= 4.0:
                found.append("ドライブ")
    if not moves and not found and attack["tries"] and attack["end"] - attack["t"] >= 3:
        found.append("1対1")
    return list(dict.fromkeys(found))


def off_line(p, a, b):
    """点pから、aとbを結ぶ線分までの距離"""
    ax, ay = b[0] - a[0], b[1] - a[1]
    w = max(0.0, min(1.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / max(ax * ax + ay * ay, 1e-9)))
    return math.dist(p, (a[0] + w * ax, a[1] + w * ay))


def lapses(attack, possession, shots, paths, hoop, half):
    """守備の位置取りがずれた場面。

    open: 打てる場所の人が、パスが届くまでに詰められないほど空いている / lane: ボールを持つ人からゴールまで誰もいない / double: ボールに2人寄り、他が空いている
    見失った守備の人を「いない」と数えないよう、両チームの人数がそろって映っている時だけを見る。
    """
    players = list(paths.values())
    times = [attack["t"] + n * STEP for n in range(int((attack["end"] - attack["t"]) / STEP) + 1)]
    now = {t: [(k, p) for k in players if (p := k.at(t))] for t in times}
    sides = {t: ([q for q in now[t] if q[0].team == attack["team"]], [q for q in now[t] if q[0].team != attack["team"]]) for t in times}
    size = max((min(len(a), len(b)) for a, b in sides.values()), default=0)
    holds = [h for h in possession["holds"] if h["end"] >= attack["t"] and h["start"] <= attack["end"]]
    moves = [m for m in possession["moves"] if m["kind"] == "pass"]
    live = attack["t"]
    if half:  # 3x3では、外へ出すまで攻められない。それまで守備が離れているのは当然
        live = next((t for t in times if (p := next((p for h in holds if h["start"] <= t <= h["end"] for k, p in now[t] if k.id == h["id"] and k.team == attack["team"]), None)) and math.dist(p, hoop) >= CLEAR), math.inf)
    seen = {}
    for t in times:
        if t < live:
            continue
        own, rivals = sides[t]
        if len(own) != size or len(rivals) != size or size < 2:
            continue
        # リバウンドを争っている間や、シュートが飛んでいる間は位置取りの問題ではない
        if any(s["t"] - .2 <= t <= s["end"] + 2.0 for s in shots):
            continue
        ball = next((h["id"] for h in holds if h["start"] <= t <= h["end"]), None)
        coming = next((m["to"] for m in moves if m["t"] <= t <= m["end"]), None)
        spot = next((p for k, p in own if k.id == (coming if ball is None else ball)), None)
        if spot is None:
            continue  # 審判が持っているなど、試合が止まっているかもしれない
        gaps = {k.id: min(math.dist(p, q) for _, q in rivals) for k, p in own}
        reach = {k.id: p for k, p in own if math.dist(p, hoop) <= RANGE}
        for id in reach:
            if gaps[id] >= FREE + HELP * math.dist(reach[id], spot):
                seen.setdefault(("open", id), []).append(t)
        if ball is None:
            continue
        if 2.0 <= math.dist(spot, hoop) <= RANGE and all(off_line(q, spot, hoop) > LANE for _, q in rivals):
            seen.setdefault(("lane", ball), []).append(t)
        if sum(math.dist(q, spot) <= CLOSE for _, q in rivals) >= 2:
            for id in reach:
                if id != ball and gaps[id] >= FREE:
                    seen.setdefault(("double", id), []).append(t)
    out = []
    for (kind, id), ts in seen.items():
        for run in split(ts, 0.35):
            if run[-1] - run[0] < LASTS[kind] - 1e-6:
                continue
            start, end = run[0], run[-1]
            where = paths[id].at(end)
            # 直前の3秒に最も長く近くにいた相手を、付いていた人とみなす
            count = {}
            for n in range(1, 31):
                t = start - n * STEP
                p = paths[id].at(t)
                near = min(((math.dist(p, q), k.id) for k in players if k.team != attack["team"] and (q := k.at(t))), default=(9, None)) if p else (9, None)
                if near[0] <= FREE:
                    count[near[1]] = count.get(near[1], 0) + 1
            shot = next((s for s in shots if s["id"] == id and start <= s["t"] <= end + 2.0), None)
            out.append({"kind": kind, "team": 1 - attack["team"], "t": round(start, 2), "end": round(end, 2), "id": id, "on": max(count, key=count.get) if count else None,
                        "gap": round(max(min(math.dist(p, q) for k in players if k.team != attack["team"] and (q := k.at(t))) for t in run if (p := paths[id].at(t))), 1),
                        "x": round(where[0], 2), "y": round(where[1], 2), "shot": result(shot) or "unknown" if shot else None})
    # 受けてすぐ打つなど、空いていた時間が短くても、フリーで打たれたものは出す
    for s in shots:
        if s["id"] in paths and paths[s["id"]].team == attack["team"] and attack["t"] <= s["t"] <= attack["end"] + .1 and (s["gap"] or 0) >= FREE:
            whole = [sum(k.team == team and k.at(s["t"] - .2) is not None for k in players) for team in (0, 1)]
            if whole == [size, size] and size >= 2 and not any(x["id"] == s["id"] and x["shot"] and x["t"] <= s["t"] <= x["end"] + 2.0 for x in out):
                out.append({"kind": "open", "team": 1 - attack["team"], "t": round(s["t"] - .5, 2), "end": s["t"], "id": s["id"], "on": None, "gap": s["gap"], "x": s["x"], "y": s["y"], "shot": result(s) or "unknown"})
    # 2人が寄って空いた場面は、フリーとしても数えない
    both = [x for x in out if x["kind"] == "double"]
    out = [x for x in out if x["kind"] != "open" or not any(d["id"] == x["id"] and d["t"] <= x["end"] and d["end"] >= x["t"] for d in both)]
    return sorted(out, key=lambda x: x["t"])


def zone(x, y, hoop, points, half):
    """打った場所の名前。左右は、ゴールに向かって見た向き。"""
    d = math.dist((x, y), hoop)
    if d <= 2.5:
        return "ゴール下"
    side = (y - hoop[1]) * (1 if hoop[0] < 14 else -1)  # 正なら左
    angle = math.degrees(math.atan2(abs(y - hoop[1]), abs(x - hoop[0])))
    where = "正面" if angle < 30 else "左" if side > 0 else "右"
    deep = points == (2 if half else 3)
    return ("ラインの外 " if deep else "ミドル ") + where


def spots(shots, paths, hoops, half):
    """場所ごと、フリーかどうかごとの成績。shots には zone と gap(相手までの距離)を書き足す。"""
    for s in shots:
        hoop = hoops[0] if half or s["x"] < 14 else hoops[1]
        s["zone"] = zone(s["x"], s["y"], hoop, s["points"], half)
        me = paths.get(s["id"])
        t = s["t"] - .2
        gaps = [math.dist((s["x"], s["y"]), q) for k in paths.values() if me and k.team != me.team and (q := k.at(t))]
        s["gap"] = round(min(gaps), 1) if gaps else None
    out = []
    for team in (0, 1):
        own = [s for s in shots if s["id"] in paths and paths[s["id"]].team == team and result(s)]
        rows = {}
        for s in own:
            names = [("place", s["zone"])] + ([("guard", "フリー" if s["gap"] >= OPEN else "相手が近い")] if s["gap"] is not None else [])
            for name in names:
                r = rows.setdefault(name, {"by": name[0], "name": name[1], "tries": 0, "made": 0, "points": 0})
                r["tries"] += 1
                r["made"] += result(s) == "made"
                r["points"] += s["points"] * (result(s) == "made")
        out.append(sorted(rows.values(), key=lambda r: (r["by"] != "place", -r["points"] / r["tries"], -r["tries"])))
    return out


def worth(attacks):
    """動きの種類と、付けた名前ごとの、攻撃1回あたりの得点"""
    out = []
    for team in (0, 1):
        rows = {}
        for a in attacks:
            if a["team"] == team and a["result"] != "unknown":
                for by, name in [("name", a["name"])] * bool(a["name"]) + [("play", p) for p in a["plays"] or ["その他"]]:
                    r = rows.setdefault((by, name), {"by": by, "name": name, "count": 0, "points": 0})
                    r["count"] += 1
                    r["points"] += a["points"]
        out.append(sorted(rows.values(), key=lambda r: (r["by"] != "name", -r["points"] / r["count"], -r["count"])))
    return out


def shape(attack, paths, hoop, start=None):
    """攻撃の始まりからの、攻める側それぞれの動き。[人, 時刻, (ゴールからの奥行き, 横)]。見えない時は nan"""
    flip = 1 if hoop[0] < 14 else -1
    start = attack["t"] if start is None else start
    times = [start + n * TICK for n in range(round(SPAN / TICK))]
    rows = [[((p[0] - hoop[0]) * flip, (p[1] - hoop[1]) * flip) if t <= attack["end"] and (p := k.at(t)) else (math.nan, math.nan) for t in times]
            for k in paths.values() if k.team == attack["team"]]
    return np.array([r for r in rows if np.isfinite(np.array(r)[:, 0]).sum() >= 4]).reshape(-1, len(times), 2)


def differ(a, b):
    """2つの動きの平均のずれ(m)。誰がどの役かは、最も合う組み合わせで決める。"""
    if not len(a) or len(a) != len(b):
        return math.inf
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    both = np.isfinite(d)
    if (both.sum(-1) < 4).any():
        return math.inf
    cost = np.where(both, d, 0).sum(-1) / both.sum(-1)
    i, j = linear_sum_assignment(cost)
    return float(cost[i, j].mean())


def similar(attack, attacks, paths, hoop_of, shifts=(-1.5, -1, -.5, 0, .5, 1, 1.5)):
    """同じチームの、動きが似た攻撃を、近い順に。左右が逆のものも探す。始まりの時刻は推定なので、少しずらして比べる。"""
    want = shape(attack, paths, hoop_of(attack))
    out = []
    for other in attacks:
        if other["t"] == attack["t"] or other["team"] != attack["team"]:
            continue
        best = math.inf, False
        for shift in shifts:
            got = shape(other, paths, hoop_of(other), other["t"] + shift)
            best = min(best, (differ(want, got), False), (differ(want, got * (1, -1)), True))
        if best[0] <= ALIKE:
            out.append({"t": other["t"], "gap": round(best[0], 2), "mirror": best[1]})
    return sorted(out, key=lambda x: x["gap"])


def paths_of(tracks):
    return {k["id"]: Path(k) for k in tracks if k["team"] >= 0 and k["points"]}


def study(tracks, possession, shots, screens, attacks, names, hidden, hoops, half):
    """derive() から呼ぶ。screens、shots、attacks に書き足し、守備のずれと成績を返す。

    names: 人が攻撃に付けた名前 [{"t", "name"}]。t は攻撃の真ん中の時刻なので、軌跡を直して始まりが少し動いても外れない
    hidden: 人が「違う」とした守備のずれの時刻
    """
    paths = paths_of(tracks)
    aim = lambda a: goal(a, shots, paths, hoops, half)
    for s in screens:
        near = min(attacks, key=lambda a: max(a["t"] - s["t"], s["t"] - a["end"], 0), default=None)
        s.update(after_screen(s, paths, aim(near) if near else hoops[0], possession["moves"], shots))
    places = spots(shots, paths, hoops, half)
    found = []
    for a in attacks:
        a["plays"] = plays(a, screens, possession, shots, paths, aim(a))
        a["name"] = next((n["name"] for n in reversed(names) if a["t"] <= n["t"] <= a["end"]), "")
        found += lapses(a, possession, shots, paths, aim(a), half)
    return {"lapses": [x for x in found if not any(abs(x["t"] - t) <= .5 for t in hidden)], "spots": places, "worth": worth(attacks)}


def alike(t, tracks, shots, attacks, hoops, half, most=6):
    """時刻tの攻撃に似た攻撃"""
    paths = paths_of(tracks)
    attack = next((a for a in attacks if a["t"] - .01 <= t <= a["end"] + .01), None)
    if not attack:
        raise ValueError("攻撃がありません")
    return similar(attack, attacks, paths, lambda a: goal(a, shots, paths, hoops, half))[:most]
