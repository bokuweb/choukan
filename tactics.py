"""スクリーン、攻撃ごとのまとめ、選手別・チーム別のスタッツ。

どちらも保存せず、軌跡・保持者・シュートから毎回求めるので、番号やチームの手修正に追従する。
"""
import bisect
import math

STEP = 0.1       # 秒。判定の刻み
TOUCH = 1.2      # m。スクリーナーと守る人の間隔
STILL = 1.5      # m/秒。壁になる瞬間のスクリーナーの速さ
HOLD = 0.3       # 秒。守る人の横にいる時間
USE = 2.0        # m。ボールを持つ人がスクリーナーの横を通る間隔
DRIVE = 1.5      # m/秒。横を抜けるときの、ボールを持つ人の速さ
REBOUND = 3.0    # 秒。シュートのあと、こぼれ球を争っているとみなす時間
LONG = 3.0       # 秒。これより短い軌跡は使わない
SETTLED = 1.0    # 秒。これだけ持っていれば、リバウンドの競り合いは終わったとみなす
BESIDE = 1.5     # m。止まった味方の、すぐ横を抜けたとみなす間隔
OPENED = 1.5     # m。壁で遅れた守る人との間隔が、これだけ開く
BRIEF = 2.5      # 秒。シュートもパスもなくこれより短い保持は、こぼれ球や、再開前に相手へ渡すチェックボールとみなす
GRAB = 0.5       # 秒。相手がリバウンドを取ったとみなす保持
KEPT = 0.8       # 秒。奪ったとみなす保持
PAUSE = 10.0     # 秒。同じチームが続けて持っても、これだけ空けば別の攻撃とみなす
LOST = 3.0       # 秒。この間に相手が持てば、ボールを失ったとみなす
GRIP = 0.25      # 秒。リバウンドを取ったとみなす保持。これより短いのは、弾いただけのことが多い
LOOSE = 3.0      # 秒。外れてからこの間に持った人を、リバウンドを取った人とみなす
GOING = 5.0      # 秒。これより短い攻撃は、再開前の受け渡しと区別できない
SNATCH = 1.0     # 秒。失ってから相手が持つまで。これより長ければ、シュートや外に出たボールのことが多い
RAN = 3.0        # m。取った人が、2秒でこれだけ動けば、奪って攻めに出たとみなす
MARK = 3.0       # m。守る人が、ボールを持つ人についている距離


class Path:
    """軌跡を時刻で引けるようにしたもの。見失っている間は None。"""

    def __init__(self, track, slack=0.35):
        self.id, self.team, self.points, self.slack = track["id"], track["team"], track["points"], slack
        self.times = [p[0] for p in self.points]

    def at(self, t):
        i = bisect.bisect_left(self.times, t)
        a, b = self.points[max(i - 1, 0)], self.points[min(i, len(self.points) - 1)]
        if a[0] <= t <= b[0] and b[0] - a[0] <= 2 * self.slack:
            w = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0
            return a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2])
        near = min((a, b), key=lambda p: abs(p[0] - t))
        return tuple(near[1:]) if abs(near[0] - t) <= self.slack else None

    def speed(self, t, half=0.25):
        a, b = self.at(t - half), self.at(t + half)
        return math.dist(a, b) / (2 * half) if a and b else None


def screens(tracks, holds, shots=()):
    """ボールを持つ人へのスクリーン(オンボール)。

    味方が、ボールを持つ人についている相手の横でほぼ止まり、ボールを持つ人がその味方を追い越した場面。
    追い越したあと守る人が付いていけたかどうかは問わない。シュートの直後は、リバウンドの競り合いと区別できないので除く。
    """
    # 短い軌跡や、人の陰で時々見つかるだけの軌跡は、1人を二重に検出したものが多い
    dense = {k["id"]: len(k["points"]) / max(k["points"][-1][0] - k["points"][0][0], 1) for k in tracks if k["points"]}
    usual = max(dense.values(), default=0)
    players = {k["id"]: Path(k) for k in tracks if k["team"] >= 0 and k["points"] and k["points"][-1][0] - k["points"][0][0] >= LONG and dense[k["id"]] >= usual / 2}

    def guard(ball, t):
        """時刻tに、ボールを持つ人についている相手"""
        b = ball.at(t)
        near = [(math.dist(q, b), r.id) for r in players.values() if r.team != ball.team and b and (q := r.at(t))]
        gap, id = min(near, default=(math.inf, None))
        return id if gap <= MARK else None

    out = []
    for hold in holds:
        ball = players.get(hold["id"])
        if not ball:
            continue
        steps = [n * STEP for n in range(math.ceil(hold["start"] / STEP), math.floor(hold["end"] / STEP) + 1)]
        for mate in players.values():
            if mate.id == ball.id or mate.team != ball.team:
                continue
            if (found := opened(ball, mate, players.values(), hold)):
                used, rival = found
                x, y = mate.at(used)
                # シュートのあとに持ち直して落ち着いていれば、リバウンドの競り合いではない
                if not any(s["t"] <= used <= s["end"] + REBOUND and hold["start"] < s["end"] for s in shots):
                    out.append({"t": round(used, 2), "end": round(used, 2), "by": mate.id, "for": ball.id, "on": rival, "x": round(x, 2), "y": round(y, 2)})
            for rival in players.values():
                if rival.team == ball.team:
                    continue
                times = [t for t in steps if (p := mate.at(t)) and (q := rival.at(t)) and (b := ball.at(t)) and math.dist(p, q) <= TOUCH and math.dist(p, b) <= 4]
                for run in split(times):
                    slow = min((v for t in run if (v := mate.speed(t)) is not None), default=math.inf)
                    if run[-1] - run[0] < HOLD - 1e-6 or slow > STILL:
                        continue
                    # 守る人が壁に当たるのは、ボールを持つ人が抜けた少しあとになることもある
                    used = overtakes(ball, mate, max(run[0] - 1.0, hold["start"]), min(run[-1] + 0.6, hold["end"]))
                    if used is None or rival.id not in (guard(ball, used), guard(ball, used - 0.5)):
                        continue
                    if any(s["t"] <= used <= s["end"] + REBOUND for s in shots):
                        continue
                    x, y = mate.at(used)
                    start = min(run[0], used)
                    out.append({"t": round(start, 2), "end": round(max(used, start), 2), "by": mate.id, "for": ball.id, "on": rival.id, "x": round(x, 2), "y": round(y, 2)})
    out.sort(key=lambda s: s["t"])
    kept = []
    for s in out:  # 同じ壁を、守る人の入れ替わりなどで二度数えない
        if not any(s["by"] == k["by"] and s["t"] - k["end"] <= 1.0 for k in kept):
            kept.append(s)
    return kept


def opened(ball, mate, players, hold):
    """守る人が壁に触れず回り込んだ場面。止まった味方のすぐ横を抜けた直後に、ついていた相手との間隔が大きく開く。"""
    times = [t for n in range(math.ceil(hold["start"] / STEP), math.floor(hold["end"] / STEP) + 1) if ball.at(t := n * STEP) and mate.at(t)]
    if not times:
        return None
    gap = lambda path, t: math.dist(p, b) if (p := path.at(t)) and (b := ball.at(t)) else None
    used = min(times, key=lambda t: gap(mate, t))
    slow = min((v for d in (-.4, -.2, 0, .2) if (v := mate.speed(used + d)) is not None), default=math.inf)
    if used - hold["start"] < SETTLED or gap(mate, used) > BESIDE or slow > STILL or (ball.speed(used) or 0) < DRIVE:
        return None
    for rival in players:
        if rival.team != ball.team:
            before = [g for d in (-1, -.8, -.6, -.4) if (g := gap(rival, used + d)) is not None]
            after = [g for d in (.2, .4, .6, .8, 1) if (g := gap(rival, used + d)) is not None]
            if before and after and min(before) <= BESIDE and max(after) - min(before) >= OPENED:
                return used, rival.id
    return None


def split(times, gap=0.25):
    runs = []
    for t in times:
        if runs and t - runs[-1][-1] <= gap:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def overtakes(ball, mate, start, end):
    """ボールを持つ人が、味方のすぐ横を自分から動いて追い越した時刻。なければ None。"""
    t = start
    while t <= end:
        a, b, c, p = ball.at(t - 0.4), ball.at(t), ball.at(t + 0.4), mate.at(t)
        if a and b and c and p and math.dist(b, p) <= USE and math.dist(a, c) >= DRIVE * 0.8:
            way = c[0] - a[0], c[1] - a[1]
            ahead = lambda q: (p[0] - q[0]) * way[0] + (p[1] - q[1]) * way[1]  # 進む向きで、味方がまだ前にいるか
            if ahead(a) > 0 >= ahead(c):
                return t
        t += STEP
    return None


def result(shot):
    """手で記録した成否を優先し、なければ推定を使う。"""
    return shot["mark"] or shot["guess"]


def took_off(path, start):
    """start にボールを取った人が、そのあと2秒で RAN 以上動いたか。再開前に立ったまま受け取るチェックボールと分ける。"""
    way = [p for n in range(9) if (p := path.at(start + 0.25 * n))]
    return sum(math.dist(p, q) for p, q in zip(way, way[1:])) >= RAN


def attacks(tracks, possession, shots, screens):
    """1チームが続けてボールを持った区間。攻撃側のリバウンドのあとは同じ攻撃とし、得点が入れば終わる。

    end は、決まれば made、最後のシュートを外せば miss、成否が分からなければ unknown、打たずに相手へ渡れば lost、止まれば stop。
    """
    team = {k["id"]: k["team"] for k in tracks if k["team"] >= 0}
    events = [(h["start"], h["end"], h["id"], None) for h in possession["holds"]] + [(s["t"], s["end"], s["id"], s) for s in shots]
    out = []
    for start, end, id, shot in sorted(events, key=lambda e: (e[0], e[3] is not None)):
        side = team.get(id, out[-1]["team"] if out and shot else None)
        if side is None:
            continue
        if not out or out[-1]["team"] != side or out[-1]["over"]:
            out.append({"team": side, "start": start, "until": end, "held": 0.0, "shots": [], "over": False})
        a = out[-1]
        a["until"] = max(a["until"], end)
        if shot:
            a["shots"].append(shot)
            a["over"] = result(shot) == "made"
        else:
            a["held"] += end - start
    whole, paths = [], {k["id"]: Path(k) for k in tracks if k["team"] >= 0 and k["points"]}
    for a in out:
        passed = any(m["kind"] == "pass" and team.get(m["from"]) == a["team"] and a["start"] <= m["t"] <= a["until"] for m in possession["moves"])
        last = whole[-1] if whole else None
        first = next((h for h in possession["holds"] if h["id"] in paths and team[h["id"]] == a["team"] and h["start"] >= a["start"]), None)
        # 打たれる前に奪って走り出していれば、すぐ取り返されても1回の攻撃
        stolen = last and last["team"] != a["team"] and not last["shots"] and a["held"] >= KEPT and first and took_off(paths[first["id"]], first["start"])
        if not a["shots"] and not passed and not stolen and a["held"] < BRIEF:
            if last and last["team"] != a["team"] and last["shots"] and a["held"] >= GRAB:
                last["over"] = True  # 外したあとに相手が取ったので、次に持っても新しい攻撃
            continue
        if last and last["team"] == a["team"] and not last["over"] and a["start"] - last["until"] <= PAUSE:
            last.update(until=max(last["until"], a["until"]), held=last["held"] + a["held"], shots=last["shots"] + a["shots"], over=a["over"])
        else:
            whole.append(a)
    done = []
    for n, a in enumerate(whole):
        rival = next((b for b in whole[n + 1:n + 2] if b["team"] != a["team"] and b["start"] - a["until"] <= LOST), None)
        end = {"made": "made", "miss": "miss", None: "unknown"}[result(a["shots"][-1])] if a["shots"] else "lost" if rival else "stop"
        inside = lambda t: a["start"] <= t <= a["until"]
        done.append({"team": a["team"], "t": round(a["start"], 2), "end": round(a["until"], 2), "result": end,
                     "points": sum(s["points"] for s in a["shots"] if result(s) == "made"), "tries": len(a["shots"]),
                     "auto": any(not s["mark"] for s in a["shots"]),
                     "passes": sum(m["kind"] == "pass" and team.get(m["from"]) == a["team"] and inside(m["t"]) for m in possession["moves"]),
                     "screens": sum(team.get(s["by"]) == a["team"] and inside(s["t"]) for s in screens)})
    return done


def links(moves):
    """味方どうしのパスの本数 [出した人, 受けた人, 本数] を、多い順に"""
    count = {}
    for m in moves:
        if m["kind"] == "pass":
            count[m["from"], m["to"]] = count.get((m["from"], m["to"]), 0) + 1
    return [[a, b, n] for (a, b), n in sorted(count.items(), key=lambda c: (-c[1], c[0]))]


def losses(tracks, possession, attacks):
    """打てずに相手へ渡った攻撃 [(失った人, 取った人, 時刻)]。

    保持者が相手に移るたびに数えると、守る人がボールに触れただけの所や、再開前に立ったまま渡すチェックボールまで入る。
    続いていた攻撃が途切れ、取った人がすぐ動き出した場面だけを数える。
    """
    paths, out = {k["id"]: Path(k) for k in tracks if k["team"] >= 0 and k["points"]}, []
    for a, b in zip(attacks, attacks[1:]):
        if a["result"] != "lost" or b["team"] == a["team"] or a["end"] - a["t"] < GOING:
            continue
        held = lambda x: [h for h in possession["holds"] if h["id"] in paths and paths[h["id"]].team == x["team"] and x["t"] - 0.01 <= h["start"] <= x["end"]]
        mine, theirs = held(a), held(b)
        if not mine or not theirs or theirs[0]["start"] - mine[-1]["end"] > SNATCH:
            continue
        if took_off(paths[theirs[0]["id"]], theirs[0]["start"]):
            out.append((mine[-1]["id"], theirs[0]["id"], a["end"]))
    return out


def fastest(points, window=1.0, share=0.005):
    """速さの上の方の値(m/秒)。1秒ごとの平均で、上から0.5%の所。番号の入れ替わりで一瞬だけ跳ぶことがあるので、最大値は使わない。"""
    speeds, j = [], 0
    for i, (t, x, y) in enumerate(points):
        j = max(j, i)
        while j < len(points) - 1 and points[j][0] - t < window - 0.02 and points[j + 1][0] - points[j][0] <= 0.35:
            j += 1
        if window - 0.02 <= points[j][0] - t <= window + 0.35:
            speeds.append(math.dist((x, y), points[j][1:]) / (points[j][0] - t))
    return sorted(speeds)[int(len(speeds) * (1 - share))] if len(speeds) >= 10 else 0.0


def rebounder(shot, following, holds):
    """外れたあと、最初に落ち着いて持った人の保持。弾いただけの人は数えない。"""
    limit = min(shot["end"] + LOOSE, following["t"] if following else math.inf)
    return next((h for h in holds if shot["end"] - 0.1 <= h["start"] <= limit and h["end"] - h["start"] >= GRIP - 1e-6), None)


def stats(tracks, possession, shots, screens, attacks=()):
    """選手別とチーム別の集計。auto は、手で確かめていない推定を含む数。割合は、成否の分からないシュートを除いて求める。

    フリースローは free_ にだけ数え、シュートの本数と成功率には入れない。
    """
    blank = lambda: {"points": 0, "made": 0, "tries": 0, "unknown": 0, "auto": 0, "near_made": 0, "near_tries": 0, "far_made": 0, "far_tries": 0, "free_made": 0, "free_tries": 0,
                     "assists": 0, "passes": 0, "turnovers": 0, "steals": 0, "rebounds": 0, "offensive": 0, "defensive": 0,
                     "screens": 0, "held": 0.0, "distance": 0.0, "seconds": 0.0, "top": 0.0}
    team = {k["id"]: k["team"] for k in tracks if k["team"] >= 0}
    players = {id: blank() for id in team}

    def add(id, key, value=1):
        if id in players:
            players[id][key] += value

    for k in tracks:
        add(k["id"], "distance", k["distance"])
        add(k["id"], "seconds", k.get("seconds", 0))
        add(k["id"], "top", fastest(k["points"]))
    for h in possession["holds"]:
        add(h["id"], "held", h["end"] - h["start"])
    for m in possession["moves"]:
        if m["kind"] == "pass":
            add(m["from"], "passes")
    for lost, got, _ in losses(tracks, possession, attacks):
        add(lost, "turnovers")
        add(got, "steals")
    for s in screens:
        add(s["by"], "screens")
    for s, following in zip(shots, [*shots[1:], None]):
        end = result(s)
        add(s["id"], "tries", int(not s.get("free")))
        add(s["id"], "auto", int(not s["mark"]))
        zone = "free" if s.get("free") else "far" if s.get("far") else "near"
        if end is None:
            add(s["id"], "unknown")
            continue
        add(s["id"], zone + "_tries")
        if end == "made":
            add(s["id"], "made", int(zone != "free"))
            add(s["id"], zone + "_made")
            add(s["id"], "points", s["points"])
            # 2秒以内に味方から受けて決めたら、その味方のアシスト
            given = [m for m in possession["moves"] if m["kind"] == "pass" and m["to"] == s["id"] and 0 <= s["t"] - m["end"] <= 2.0]
            if given and zone != "free":
                add(given[-1]["from"], "assists")
        elif (got := rebounder(s, following, possession["holds"])):
            add(got["id"], "rebounds")
            if s["id"] in team and got["id"] in team:
                add(got["id"], "offensive" if team[got["id"]] == team[s["id"]] else "defensive")
    teams = [blank(), blank()]
    for id, own in players.items():
        for key, value in own.items():
            row = teams[team[id]]
            row[key] = max(row[key], value) if key == "top" else row[key] + value
    share = lambda n, of: round(100 * n / of, 1) if of else None
    for row in (*players.values(), *teams):
        known = row["near_tries"] + row["far_tries"]
        row.update(rate=share(row["made"], known), near_rate=share(row["near_made"], row["near_tries"]), far_rate=share(row["far_made"], row["far_tries"]),
                   worth=round((row["points"] - row["free_made"]) / known, 2) if known else None,
                   pace=round(60 * row["distance"] / row["seconds"], 1) if row["seconds"] else None,
                   **{key: round(row[key], 1) for key in ("held", "distance", "seconds", "top")})
    for row, other in (teams, teams[::-1]):  # 取れるはずだったリバウンドのうち、実際に取った割合
        row["offensive_rate"] = share(row["offensive"], row["offensive"] + other["defensive"])
        row["defensive_rate"] = share(row["defensive"], row["defensive"] + other["offensive"])
    return {"players": {str(id): row for id, row in players.items()}, "teams": teams}
