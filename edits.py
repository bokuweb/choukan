"""自動追跡の誤りを人が直すための操作。入力は変更せず、新しい軌跡の一覧を返す。"""
import copy

import numpy as np

MAX_OVERLAP = 0.5  # 秒。見失う前後の短い重なりだけ許す


def measure(k):
    """移動距離と追跡時間を点列から計算し直す。見失った区間(1秒超)は含めない。"""
    p = np.array(k["points"])
    gaps = np.diff(p[:, 0])
    ok = gaps <= 1.0
    step = np.linalg.norm(np.diff(p[:, 1:], axis=0), axis=1)
    k["distance"], k["seconds"] = round(float(step[ok].sum()), 2), round(float(gaps[ok].sum()), 2)
    return k


def _find(tracks, id):
    for k in tracks:
        if k["id"] == id:
            return k
    raise ValueError("軌跡がありません")


def _cut(k, t):
    return [p for p in k["points"] if p[0] < t], [p for p in k["points"] if p[0] >= t]


def merge(tracks, id, other):
    tracks = copy.deepcopy(tracks)
    a, b = _find(tracks, id), _find(tracks, other)
    if a is b:
        raise ValueError("別の軌跡を選んでください")
    first, second = sorted((a, b), key=lambda k: k["points"][0][0])
    end = first["points"][-1][0]
    if min(end, second["points"][-1][0]) - second["points"][0][0] > MAX_OVERLAP:
        raise ValueError("同じ時間に両方が映っているため、つなげません")
    a["points"] = first["points"] + [p for p in second["points"] if p[0] > end]
    a["name"] = a.get("name") or b.get("name") or ""
    tracks.remove(b)
    measure(a)
    return tracks


def split(tracks, id, t):
    tracks = copy.deepcopy(tracks)
    k = _find(tracks, id)
    before, after = _cut(k, t)
    if not before or not after:
        raise ValueError("この軌跡の途中の時刻で分けてください")
    new = {**k, "id": max(x["id"] for x in tracks) + 1, "name": "", "points": after}
    k["points"] = before
    tracks.append(measure(new))
    measure(k)
    return tracks


def swap(tracks, id, other, t):
    """時刻t以降の動きを2人の間で入れ替える。"""
    tracks = copy.deepcopy(tracks)
    a, b = _find(tracks, id), _find(tracks, other)
    if a is b:
        raise ValueError("別の軌跡を選んでください")
    (a1, a2), (b1, b2) = _cut(a, t), _cut(b, t)
    if not (a1 and b1 and (a2 or b2)):
        raise ValueError("2人とも、この時刻より前から映っている必要があります")
    a["points"], b["points"] = a1 + b2, b1 + a2
    measure(a), measure(b)
    return tracks


def update(tracks, id, name=None, team=None):
    tracks = copy.deepcopy(tracks)
    k = _find(tracks, id)
    if name is not None:
        k["name"] = name.strip()[:20]
    if team is not None:
        if team not in (-1, 0, 1):
            raise ValueError("チームの指定が正しくありません")
        k["team"] = team
    return tracks
