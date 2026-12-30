"""TrackID3x3の正解(画像上の箱・コート座標)と比べ、工程ごとの誤差を出す。"""
import sys
import time
from collections import defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import pipeline as pl

DIR = "samples/trackid3x3/"
# 同梱の court_keypoints/Indoor.ndjson から。コート座標はエンドラインを x=0 とするFIBA寸法(m)
IMAGE = [(509.651, 346.444), (672.743, 365.434), (877.993, 388.851), (1182.068, 423.028), (478.793, 420.87), (710.793, 464.161), (121.543, 430.87), (983.043, 678.37)]
COURT = [(0, 0), (0, 5.05), (0, 9.95), (0, 15), (5.8, 5.05), (5.8, 9.95), (9.5, 0), (9.5, 15)]


def truth(clip):
    boxes, court = defaultdict(dict), defaultdict(dict)
    for line in open(f"{DIR}{clip}.mot.txt"):
        f, i, x, y, w, h = map(float, line.split(",")[:6])
        boxes[int(f)][int(i)] = (x, y, x + w, y + h)
    for line in open(f"{DIR}{clip}.court.txt"):
        f, i, x, y = line.split(",")[:4]
        court[int(f)][int(i)] = np.array([float(x), float(y)]) / 100
    return boxes, court


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def detection(clip, seen, H):
    boxes, _ = truth(clip)
    fps = cv2.VideoCapture(f"{DIR}{clip}.mp4").get(cv2.CAP_PROP_FPS)
    hit = total = extra = 0
    for t, found in seen:
        found = [b for b in found if pl.on_court(pl.foot(H, b))]
        gt = list(boxes[round(t * fps) + 1].values())
        m = np.array([[iou(a, b) for b in found] for a in gt]).reshape(len(gt), len(found))
        ok = sum(m[i, j] >= .5 for i, j in zip(*linear_sum_assignment(-m)))
        hit, total, extra = hit + ok, total + len(gt), extra + len(found) - ok
    return hit / total, extra / len(seen)


def tracking(clip, result, gate=1.0):
    """各時刻で軌跡と正解を1m以内で対応づけ、位置誤差・カバー率・ID切替を数える。"""
    _, court = truth(clip)
    fps = cv2.VideoCapture(f"{DIR}{clip}.mp4").get(cv2.CAP_PROP_FPS)
    at = defaultdict(dict)
    for k in result["tracks"]:
        for t, x, y in k["points"]:
            at[round(t * fps) + 1][k["id"]] = np.array([x, y])
    err, total, extra, switches, last = [], 0, 0, 0, {}
    for f, preds in sorted(at.items()):
        gt = {i: p for i, p in court.get(f, {}).items() if pl.on_court(p)}
        gi, pi = list(gt), list(preds)
        total += len(gi)
        d = np.array([[np.linalg.norm(gt[a] - preds[b]) for b in pi] for a in gi]).reshape(len(gi), len(pi))
        # CLEAR MOTと同じく、前の対応がまだ範囲内なら優先する(近接時の揺れを切替と数えない)
        cost = np.where(d <= gate, d, 1e3)
        for i, a in enumerate(gi):
            if last.get(a) in preds and d[i, pi.index(last[a])] <= gate:
                cost[i, pi.index(last[a])] -= 100
        used = 0
        for i, j in zip(*linear_sum_assignment(cost)):
            if d[i, j] <= gate:
                err.append(d[i, j]); used += 1
                switches += last.get(gi[i], pi[j]) != pi[j]
                last[gi[i]] = pi[j]
        extra += len(pi) - used
    return dict(mean=np.mean(err), p90=np.percentile(err, 90), cover=len(err) / total, extra=extra / len(at), switches=switches, tracks=len(result["tracks"]))


if __name__ == "__main__":
    H, e = pl.fit_homography(IMAGE, COURT)
    print(f"位置合わせ誤差(クリック点) {e:.3f} m")
    name = sys.argv[1] if len(sys.argv) > 1 else "rfdetr"
    for clip in sys.argv[2:] or ["S1T1", "S3T4", "S2T4", "S5T4"]:
        seen, start = [], time.time()
        result = pl.analyze(f"{DIR}{clip}.mp4", H, name, on_boxes=lambda t, b: seen.append((t, b)))
        speed = len(seen) / (time.time() - start)
        r, x = detection(clip, seen, H)
        s = tracking(clip, result)
        print(f"{clip} {name:7} 検出率{r:.1%} 余分{x:.2f}人/枚 {speed:.1f}枚/秒 | 位置 平均{s['mean']:.2f}m P90 {s['p90']:.2f}m "
              f"カバー{s['cover']:.1%} 余分{s['extra']:.2f} ID切替{s['switches']} 軌跡{s['tracks']}")
