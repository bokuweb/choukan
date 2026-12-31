"""背番号を読むモデルを、合成したビブスの画像だけで学習する。

    uv run train_jersey.py フォントのあるフォルダ... [--steps 14000]

数字の形の種類が要るので、手元のフォント(ttf / otf)のフォルダを渡す。実際の映像も外部のデータも使わない。
"""
import argparse
import math
import random
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import jersey


REUSE = 8  # 合成した1組を平均で何回使うか


def shape(font, digit):
    m = font.getmask(digit)
    return np.array(m, np.uint8).reshape(m.size[::-1])


def usable(path):
    """0〜9がそれぞれ違う形で、極端に細くないフォントだけを使う。"""
    try:
        font = ImageFont.truetype(str(path), 60)
        shapes = [shape(font, str(d)) for d in range(10)]
    except Exception:
        return False
    if any(min(s.shape) < 8 or not 24 <= s.shape[0] <= 80 for s in shapes) or len({s.tobytes() for s in shapes}) < 10:
        return False
    if np.ptp([s.shape[0] for s in shapes]) > 6:  # 高さのそろわない飾り数字
        return False
    ink = np.mean([(s > 128).mean() for s in shapes])
    return .22 <= ink <= .75


def color():
    """服の色。鮮やかな色と、白・黒・灰色。"""
    if random.random() < .25:
        v = random.choice([random.randint(0, 60), random.randint(180, 255), random.randint(60, 180)])
        return np.array([v + random.randint(-8, 8) for _ in range(3)], float).clip(0, 255)
    hsv = np.uint8([[[random.randrange(180), random.randint(70, 255), random.randint(70, 255)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)


def far(base):
    """服と見分けられる数字の色。"""
    while True:
        c = color() if random.random() < .4 else np.full(3, random.choice([random.randint(0, 60), random.randint(200, 255)]), float)
        if abs(c.mean() - base.mean()) > 60 or np.linalg.norm(c - base) > 130:
            return c


def smooth_noise(h, w, cells, low, high):
    return cv2.resize(np.random.uniform(low, high, (max(cells * h // w, 2), cells)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def rough(h, w, strength):
    """布の細かいしわ、芝や床のざらつき。大小の模様を重ねる。"""
    out = np.zeros((h, w), np.float32)
    for cells in (8, 20, 48):
        out += smooth_noise(h, w, cells, -1, 1) * random.random()
    return out * strength


def floor(img):
    """格子や縞の床"""
    h, w = img.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    a, b, step = random.uniform(-.6, .6), random.uniform(-.6, .6), random.uniform(4, 14)
    lines = ((x + a * y) % step < step * .3) | ((y + b * x) % (step * random.uniform(.6, 1.2)) < step * .25)
    img[lines] = img[lines] * random.uniform(.6, 1.4) + random.uniform(-30, 30)


SKIN = [(120, 160, 215), (90, 130, 190), (60, 90, 140), (150, 185, 235)]


def digits(text, fonts):
    font = ImageFont.truetype(str(random.choice(fonts)), 90)
    gap = random.randint(-4, 10)
    masks = [Image.fromarray(shape(font, d)) for d in text]
    w, h = sum(m.width for m in masks) + gap * (len(masks) - 1), max(m.height for m in masks)
    out, x = Image.new("L", (w, h)), 0
    for m in masks:
        out.paste(m, (x, h - m.height))
        x += m.width + gap
    out = np.array(out)
    if random.random() < .3:
        out = cv2.dilate(out, np.ones((random.randint(2, 5),) * 2, np.uint8))
    return out


def person(img, fonts, cx, width, number):
    """胴体を1人描き、数字のうち見えている割合を返す。"""
    H, W = img.shape[:2]
    top, bottom = int(H * random.uniform(-.05, .15)), int(H * random.uniform(.8, 1.2))
    shirt, lower, sleeve = color(), color(), color() if random.random() < .6 else np.array(random.choice(SKIN), float)
    cv2.rectangle(img, (int(cx - width * .5), bottom - 4), (int(cx + width * .48), H), lower.tolist(), -1)
    for side in (-1, 1):  # 腕は胴の後ろ
        if random.random() < .8:
            a = (int(cx + side * width * .45), top + int(H * .1))
            b = (int(cx + side * width * random.uniform(.5, 1.0)), int(H * random.uniform(.25, .75)))
            cv2.line(img, a, b, sleeve.tolist(), int(width * random.uniform(.14, .28)))
    s = width / 2
    body = np.array([[cx - s * .75, top], [cx - s * .25, top + H * .03], [cx + s * .25, top + H * .03], [cx + s * .75, top], [cx + s, top + H * .3],
                     [cx + s * random.uniform(.85, 1.05), bottom], [cx - s * random.uniform(.85, 1.05), bottom], [cx - s, top + H * .3]])
    body += np.random.uniform(-.05, .05, body.shape) * width
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [body.astype(np.int32)], 255)
    layer = np.empty((H, W, 3), np.float32)
    layer[:] = shirt
    visible = 0.0
    if number is not None:
        g = digits(number, fonts)
        size = H * random.uniform(.22, .5)  # 数字の高さ
        k, squeeze = size / g.shape[0], random.uniform(.7, 1.1)
        turn = random.random()
        if turn < .35:
            squeeze *= random.uniform(.45, 1)  # 横を向いて細く見える
        angle, shear = math.radians(random.gauss(0, 9)), random.gauss(0, .12)
        A = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]) @ np.array([[1, shear], [0, 1]]) @ np.diag([k * squeeze, k])
        w_drawn = g.shape[1] * k * squeeze
        if w_drawn > width * .85:
            A = A @ np.diag([width * .85 / w_drawn, 1])
        shift = random.gauss(0, .1) if turn >= .35 else random.uniform(-.6, .6)
        center = np.array([cx + shift * width, top + (bottom - top) * random.uniform(.28, .6)])
        M = np.column_stack([A, center - A @ np.array([g.shape[1] / 2, g.shape[0] / 2])])
        ink = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_AREA).astype(np.float32) / 255
        whole = cv2.warpAffine(g, M + [[0, 0, W], [0, 0, 0]], (3 * W, H), flags=cv2.INTER_AREA).astype(np.float32).sum() / 255
        paint = far(shirt)
        layer = layer * (1 - ink[..., None]) + paint * ink[..., None]
        visible = ink, whole, mask.copy()
    if random.random() < .5:  # 縁取り
        cv2.polylines(layer, [body.astype(np.int32)], True, far(shirt).tolist(), random.randint(1, 7))
    layer *= smooth_noise(H, W, random.randint(3, 7), random.uniform(.55, .95), 1.12)[..., None]  # しわと影
    layer *= 1 + rough(H, W, random.uniform(0, .16))[..., None]
    a = (mask / 255.0)[..., None]
    img[:] = img * (1 - a) + layer.clip(0, 255) * a
    cv2.ellipse(img, (int(cx), top - int(H * .02)), (int(width * .2), int(H * .1)), 0, 0, 360, random.choice([(25, 25, 30), (40, 50, 80), (150, 180, 220)]), -1)
    return visible


def sample(fonts):
    """(画像, 番号)。数字の一部が隠れた画像は「読めない」とし、10の片方だけを見て1と読むのを防ぐ。"""
    H = 104
    W = int(H * random.choice([1.19, random.uniform(.6, 1.19)]))
    img = np.empty((H, W, 3), np.float32)
    img[:] = color()
    for _ in range(random.randint(0, 6)):
        p = [(random.randint(-20, W + 20), random.randint(-20, H + 20)) for _ in range(2)]
        if random.random() < .4:
            cv2.rectangle(img, *p, color().tolist(), -1)
        else:
            cv2.line(img, *p, color().tolist(), random.randint(1, 6))
    if random.random() < .4:
        floor(img)
    img[:] = (img * (smooth_noise(H, W, 5, .8, 1.1) + rough(H, W, random.uniform(0, .25)))[..., None]).clip(0, 255)
    any_number = lambda: str(random.randint(0, 99) if random.random() < .6 else random.randint(0, 19))
    if random.random() < .35:  # 後ろの別人
        person(img, fonts, random.choice([random.uniform(-.1, .2), random.uniform(.8, 1.1)]) * W, H * random.uniform(.35, .55), any_number() if random.random() < .7 else None)
    text = any_number() if random.random() < .9 else None
    seen = person(img, fonts, W * random.uniform(.36, .64), min(H * random.uniform(.5, .85), W * .98), text)
    cover = np.zeros((H, W), np.uint8)
    for _ in range(random.choice([0, 0, 0, 1, 1, 2])):  # 手前の腕やボール
        tint, layer = random.choice([*SKIN, tuple(color().tolist())]), np.zeros((H, W), np.uint8)
        if random.random() < .75:
            x, y = random.randint(0, W), random.randint(int(H * .2), H)
            cv2.line(layer, (x, y), (x + random.randint(-50, 50), y + random.randint(-42, 42)), 255, random.randint(7, 17))
        else:
            cv2.circle(layer, (random.randint(0, W), random.randint(int(H * .2), H)), random.randint(10, 17), 255, -1)
        img[layer > 0] = tint
        cover |= layer
    if random.random() < .15:  # 手前の別人
        before = img.copy()
        person(img, fonts, random.choice([random.uniform(-.1, .15), random.uniform(.85, 1.1)]) * W, H * random.uniform(.35, .55), any_number() if random.random() < .7 else None)
        cover |= (np.abs(img - before).max(-1) > 1).astype(np.uint8) * 255
    label = jersey.NONE
    if text is not None:
        ink, whole, mask = seen
        shown = float((ink * (mask > 0) * (cover == 0)).sum()) / max(whole, 1)
        if shown > .9:
            label = int(text)
        elif shown > .72:
            return sample(fonts)  # どちらとも言えない
    # 遠くの選手やぶれ
    small = random.uniform(.35, 1.4)
    img = cv2.resize(img, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
    if random.random() < .35:
        n = random.randint(2, 5)
        kernel = cv2.warpAffine(np.eye(n, dtype=np.float32), cv2.getRotationMatrix2D((n / 2, n / 2), random.uniform(0, 180), 1), (n, n))
        img = cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-3))
    if random.random() < .5:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(.3, .9))
    if random.random() < .6:  # スマートフォンなどの輪郭強調
        img += (img - cv2.GaussianBlur(img, (0, 0), random.uniform(.8, 2))) * random.uniform(.3, 2.5)
    img = (img - 128) * random.uniform(.6, 1.2) + 128 + random.uniform(-30, 30) + np.random.normal(0, random.uniform(0, 7), img.shape)
    img = cv2.imdecode(cv2.imencode(".jpg", img.clip(0, 255).astype(np.uint8), [1, random.randint(40, 95)])[1], 1)
    return jersey.shrink(img), label


class Samples(torch.utils.data.IterableDataset):
    def __init__(self, fonts, batch):
        self.fonts, self.batch = fonts, batch

    def __iter__(self):
        seed = torch.utils.data.get_worker_info().seed % 2 ** 32
        random.seed(seed)
        np.random.seed(seed)
        cv2.setNumThreads(1)
        while True:
            images, labels = zip(*(sample(self.fonts) for _ in range(self.batch)))
            yield torch.from_numpy(np.stack(images)), torch.tensor(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fonts", type=Path, nargs="+")
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--resume", type=Path, help="この重みから続ける")
    ap.add_argument("--out", type=Path, default=jersey.WEIGHTS)
    a = ap.parse_args()
    fonts = [p for d in a.fonts for p in sorted(d.rglob("*")) if p.suffix.lower() in (".ttf", ".otf") and usable(p)]
    print(f"フォント {len(fonts)} 種類", flush=True)
    if len(fonts) < 10:
        raise SystemExit("使えるフォントが10種類以上必要です")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    net = jersey.network()
    if a.resume:
        net.load_state_dict(torch.load(a.resume, weights_only=True))
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=a.steps)
    hit, total, kept = 0, 0, deque(maxlen=200)
    batches = iter(torch.utils.data.DataLoader(Samples(fonts, 192), batch_size=None, num_workers=a.workers, prefetch_factor=4))
    for step in range(1, a.steps + 1):
        if step <= 40 or step % REUSE == 0:
            kept.append(next(batches))
        images, y = random.choice(kept)
        # 合成は重いので、1組を何度も、色・位置・明るさを変えて使う
        x = images.to(device)[..., torch.randperm(3)].permute(0, 3, 1, 2).float() / 255 - .5
        x = torch.roll(x, (random.randint(-5, 5), random.randint(-5, 5)), (2, 3)) * random.uniform(.8, 1.2) + random.uniform(-.1, .1)
        y = y.to(device)
        out = net(x)
        count, tens, units = out.split((3, 10, 10), 1)
        none, two, skip = y == jersey.NONE, (y >= 10) & (y < jersey.NONE), -100
        entropy = lambda guess, target: torch.nn.functional.cross_entropy(guess, target, ignore_index=skip, label_smoothing=.02)
        loss = entropy(count, torch.where(none, 0, torch.where(two, 2, 1))) + entropy(tens, torch.where(two, y // 10, skip)) + entropy(units, torch.where(none, skip, y % 10))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        hit, total = hit + (jersey.numbers(out.detach()).argmax(1) == y).sum().item(), total + len(y)
        if step % 250 == 0:
            print(step, f"損失 {loss.item():.3f} 正解率 {hit / total:.3f}", flush=True)
            hit = total = 0
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, a.out)


if __name__ == "__main__":
    main()
