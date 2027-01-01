"""攻撃を終わり方で1種類に分け、シュートの打ち方とドライブを求める。数字から場面を再生する表のもとになる。

scout.py の plays が「使われた動き」を全部並べるのに対し、ここでは1回の攻撃を必ず1種類に入れるので、合計が攻撃の回数と一致する。
どれも位置だけからの推定。体の向き、踏み切る足、レイアップかフローターかは分からないので、そう呼ばない。
"""
import math

from tactics import STEP, result

KINDS = ["トランジション", "P&R ハンドラー", "P&R ロールマン", "ハンドオフ", "カット", "ドライブ", "スポットアップ", "インサイド", "1対1", "オフェンスリバウンド", "フリースロー", "その他"]
SECOND = 4.0     # 秒。外れてからこの間に打ち直せば、オフェンスリバウンドからの攻撃
FAST = 7.0       # 秒。自陣で始まり、これより早く終わればトランジション
USED = 6.0       # 秒。スクリーンを使ってからこの間に終われば、そのスクリーンによる攻撃
NEAR = 1.3       # m。受け渡しがこれより近ければハンドオフ
RIM = 3.0        # m。ゴールのすぐ近く
POST = 4.0       # 秒。ゴールの近くで受けてからこの間に打てばインサイド
TOUCHED = 1.0    # 秒。相手がこれより短く触れただけなら、味方から続けて受けたとみなす
CUT = 2.5        # m。受ける前の1.5秒で、これだけゴールへ近づいていればカット
QUICK = 2.0      # 秒。受けてからこの間に打てばスポットアップ
STILL = 1.8, 4.0  # mと秒。受けた所からこれだけしか動かず、この間に打てば、構えてからでもスポットアップ
LOOSE = 2.0      # 秒。味方の保持がこの間をあけて続けば、記録に無くてもパスとみなす
KEEP = 1.5       # 秒。これだけ持って自分で打てば1対1
DRIVEN = 3.0     # m。2秒のあいだに続けてゴールへこれだけ近づけばドライブ
DEEP = 4.0       # m。ドライブは、ゴールからこの距離まで入ったものだけ
ASIDE = 0.5      # m。ゴールへの直線からこれだけそれたら、左右どちらかへのドライブ
WING = 2.0       # m。コートの縦の中心線からこれより離れて始まれば、ミドルとベースラインを分ける
PAINT = 5.8, 2.45  # m。制限区域の奥行きと、横幅の半分
HELPED = 1.5     # m。付いていた人以外の相手がこれより寄れば、ヘルプが来た


def joined(moves, team):
    """守る側が触れただけで味方に届いたパスを、1本のパスにつなぐ。自分に戻ったものは、持ち続けたとみなして除く。"""
    out, n = [], 0
    while n < len(moves):
        m = moves[n]
        n += 1
        if m["kind"] != "pass":
            back = next((i for i in range(n, len(moves)) if team.get(moves[i]["to"]) == team.get(m["from"])), None)
            if back is not None and moves[back]["t"] - m["end"] <= TOUCHED:
                n = back + 1
                if moves[back]["to"] != m["from"]:
                    out.append({**moves[back], "t": m["t"], "from": m["from"], "kind": "pass"})
                continue
        out.append(m)
    return out


def filled(moves, holds, team):
    """味方どうしの保持が続いているのに、間のパスが記録されていない所を補う。"""
    out = list(moves)
    for a, b in zip(holds, holds[1:]):
        if (a["id"] != b["id"] and a["id"] in team and team[a["id"]] == team.get(b["id"]) and b["start"] - a["end"] <= LOOSE
                and not any(m["end"] > a["end"] - .05 and m["t"] < b["start"] + .05 for m in moves)):
            out.append({"t": a["end"], "end": b["start"], "from": a["id"], "to": b["id"], "kind": "pass"})
    return sorted(out, key=lambda m: m["t"])


def still(path, since, t):
    """受けてから打つまで、ほとんど動いていないか。跳ぶと位置がずれるので、打つ直前は見ない。"""
    way = [p for n in range(max(round((t - .3 - since) / STEP), 0) + 1) if (p := path.at(since + n * STEP))]
    return len(way) > 1 and t - since <= STILL[1] and max(math.dist(p, way[-1]) for p in way) <= STILL[0]


def caught(id, t, moves, since):
    """tに持っている人が、味方から最後に受けたパス。受けたあとに手放していれば None。"""
    got = [m for m in moves if m["kind"] == "pass" and m["to"] == id and since - .3 <= m["t"] and m["end"] <= t + .1]
    if not got:
        return None
    return None if any(m["from"] == id and got[-1]["end"] <= m["t"] < t - .1 for m in moves) else got[-1]


def handoff(move, paths):
    p, q = paths[move["from"]].at(move["t"]), paths[move["to"]].at(move["end"])
    return bool(p and q and math.dist(p, q) <= NEAR and move["end"] - move["t"] <= .6)


def drives(attack, possession, shots, paths, hoop):
    """ゴールへ切り込んだ場面。1回の保持につき、最初の1回だけ。"""
    out = []
    rivals = [k for k in paths.values() if k.team != attack["team"]]
    for h in possession["holds"]:
        me = paths.get(h["id"])
        if not me or me.team != attack["team"] or not attack["t"] - .3 <= h["start"] <= attack["end"] + .3:
            continue
        way = [(t, p) for n in range(round((h["end"] - h["start"]) / STEP) + 1) if (p := me.at(t := h["start"] + n * STEP))]
        far = [math.dist(p, hoop) for _, p in way]
        first = next((i for i in range(len(way)) if far[i] - min(far[i:i + 20]) >= DRIVEN and min(far[i:i + 20]) <= DEEP), None)
        if first is None:
            continue
        # 動き出しは、ゴールから最も遠かった所
        last = min(range(first, min(first + 20, len(way))), key=far.__getitem__)
        first = max(range(first, last + 1), key=lambda i: (far[i], i))
        (t, a), (end, _) = way[first], way[last]
        u = (hoop[0] - a[0]) / far[first], (hoop[1] - a[1]) / far[first]
        # ゴールへの直線から、左(正)と右(負)のどちらへ最もふくらんだか
        bend = max((((p[0] - a[0]) * u[1] - (p[1] - a[1]) * u[0]) for _, p in way[first:last + 1]), key=abs)
        side = None if abs(bend) < ASIDE else "left" if bend > 0 else "right"
        lane = None
        if side and abs(a[1] - hoop[1]) >= WING:
            own = (a[1] - hoop[1]) * (1 if hoop[0] < 14 else -1) > 0  # ゴールに向かって左側から始めた
            lane = "base" if own == (side == "left") else "middle"
        on = min((math.dist(q, a), k.id) for k in rivals if (q := k.at(t)))[1] if any(k.at(t) for k in rivals) else None
        helped = any(k.id != on and (q := k.at(s)) and math.dist(p, q) <= HELPED for s, p in way[first + 3:last + 1] for k in rivals)
        out.append({"t": round(t, 2), "end": round(end, 2), "id": me.id, "team": me.team, "side": side, "lane": lane,
                    "paint": any(abs(p[0] - (0 if hoop[0] < 14 else 28)) <= PAINT[0] and abs(p[1] - hoop[1]) <= PAINT[1] for _, p in way[first:last + 1]),
                    "help": helped,
                    "kick": any(m["kind"] == "pass" and m["from"] == me.id and t < m["t"] <= end + 1.0 for m in possession["moves"]),
                    "finish": any(s["id"] == me.id and t < s["t"] <= end + 1.5 for s in shots)})
    return out


def style(shot, moves, holds, paths, hoop):
    """打ち方。rim: ゴール下 / catch: 受けてすぐ / dribble: 自分で運んでから / None: 誰がどう持ったか分からない"""
    if math.dist((shot["x"], shot["y"]), hoop) <= 2.5:
        return "rim"
    if shot["id"] not in paths:
        return None
    got = caught(shot["id"], shot["t"], moves, shot["t"] - 30)
    if got and shot["t"] - got["end"] <= QUICK:
        p = paths[shot["id"]].at(got["end"])
        return "catch" if p and math.dist(p, (shot["x"], shot["y"])) <= 1.5 else "dribble"
    return "dribble" if got or any(h["id"] == shot["id"] and h["start"] <= shot["t"] and shot["t"] - h["end"] <= 1 for h in holds) else None


def finisher(attack, own, possession, paths):
    """攻撃を終わらせた人と、その時刻。打てば打った人、失えば失った人。"""
    if own:
        return own[-1]["id"] if own[-1]["id"] in paths else None, own[-1]["t"]
    mine = lambda id: id in paths and paths[id].team == attack["team"]
    held = [h for h in possession["holds"] if mine(h["id"]) and attack["t"] - .3 <= h["start"] <= attack["end"] + .3]
    return (held[-1]["id"] if held else None), attack["end"]


def kind(attack, own, who, t, screens, runs, possession, paths, hoop, half, before=None):
    """攻撃の種類。終わらせた人が、どうやってその形になったかで決める。"""
    moves = possession["moves"]
    if own and own[-1].get("free"):
        return "フリースロー"
    # 相手がはじいて攻撃が切れていても、同じチームが外した直後に打ち直していれば続きとみなす
    if own and before and result(before) != "made" and own[-1]["t"] - before["end"] <= SECOND:
        return "オフェンスリバウンド"
    if not half and t - attack["t"] <= FAST and (own or attack["result"] == "lost"):
        first = next((h for h in possession["holds"] if h["id"] in paths and paths[h["id"]].team == attack["team"] and h["end"] >= attack["t"]), None)
        p = first and paths[first["id"]].at(max(first["start"], attack["t"]))
        if p and abs(p[0] - hoop[0]) > abs(14 - hoop[0]):
            return "トランジション"
    if who is None:
        return "その他"
    got = caught(who, t, moves, attack["t"])
    since = got["end"] if got else attack["t"]
    for s in reversed(screens):
        if not (attack["t"] - .3 <= s["t"] <= t and t - s["end"] <= USED):
            continue
        if s["for"] == who and s["end"] >= since - .5:
            return "P&R ハンドラー"
        if s["by"] == who and got and got["from"] == s["for"] and got["t"] >= s["t"]:
            return "P&R ロールマン"
    if not own:  # 失った攻撃は、スクリーンのほかは決め手がない
        return "ドライブ" if any(d["id"] == who and d["t"] >= since - .3 for d in runs) else "その他"
    if got and handoff(got, paths) and t - since <= USED:
        return "ハンドオフ"
    if got and t - since <= QUICK:
        start, then, last = paths[who].at(since - 1.5), paths[who].at(since), (own[-1]["x"], own[-1]["y"])
        if start and then and math.dist(last, hoop) <= RIM and math.dist(start, hoop) - math.dist(then, hoop) >= CUT:
            return "カット"
    if got and t - since <= POST and (p := paths[who].at(since)) and math.dist(p, hoop) <= RIM and math.dist((own[-1]["x"], own[-1]["y"]), hoop) <= RIM:
        return "インサイド"
    if any(d["id"] == who and d["t"] >= since - .3 and t - d["end"] <= QUICK for d in runs):
        return "ドライブ"
    if got and (t - since <= QUICK or still(paths[who], since, t)):
        return "スポットアップ"
    held = sum(min(h["end"], t) - max(h["start"], since) for h in possession["holds"] if h["id"] == who and h["end"] > since and h["start"] < t)
    return "1対1" if held >= KEEP else "その他"


def study(attacks, possession, shots, screens, paths, aim, fixed, half, losses=()):
    """attacks に type、who、fixed、gone を、shots に style を書き足し、ドライブの一覧を返す。

    fixed: 人が直した種類 [{"t", "type"}]。t は攻撃の真ん中の時刻
    losses: tactics.losses の結果。gone は [失った人, 取った人]。チェックボールなど、失ったと言えないものは None
    """
    out = []
    team = {id: k.team for id, k in paths.items()}
    possession = {**possession, "moves": joined(filled(possession["moves"], possession["holds"], team), team)}
    last = [None, None]  # チームごとの、直前のシュート
    for a in attacks:
        hoop = aim(a)
        own = [s for s in shots if a["t"] - .01 <= s["t"] <= a["end"] + .01 and (s["id"] not in paths or paths[s["id"]].team == a["team"])]
        runs = drives(a, possession, shots, paths, hoop)
        who, t = finisher(a, own, possession, paths)
        a["gone"] = next(([lost, got] for lost, got, at in losses if at == a["end"] and lost in paths and paths[lost].team == a["team"]), None)
        for s in own:
            s["style"] = style(s, possession["moves"], possession["holds"], paths, hoop)
        before = own[-2] if len(own) > 1 else last[a["team"]]
        if own:
            last[a["team"]] = own[-1]
        said = next((f["type"] for f in reversed(fixed) if a["t"] <= f["t"] <= a["end"]), None)
        a.update(who=who, type=said or kind(a, own, who, t, screens, runs, possession, paths, hoop, half, before), fixed=bool(said),
                 shots=[s["t"] for s in own], unsure=any(result(s) is None for s in own))
        out += runs
    for s in shots:
        s.setdefault("style", None)
    return out


def periods(marks, t, near=1.0):
    """ピリオドの始まりの一覧に足す。すぐ近くにあれば、それを消す。"""
    rest = [m for m in marks if abs(m - t) > near]
    return rest if len(rest) < len(marks) else sorted([*marks, round(t, 2)])
