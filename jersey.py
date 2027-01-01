"""背番号の読み取り。合成画像だけで学習した小さなモデル(train_jersey.py)を使う。"""
from pathlib import Path

import math

import cv2
import numpy as np

SIZE = 80          # 入力画像の一辺(px)
NONE = 100         # 読めない。0〜99は番号そのもの
SURE = 0.7         # 番号を読めたとみなす確率
WORN = 0.15        # 読めた画像がこの割合より少なければ、番号のない映像とみなす
SINGLE = 3.0       # 学習には2桁の番号が約3倍多いので、その分だけ1桁を重くする
WEIGHTS = Path(__file__).with_name("jersey.pt")


def network():
    from torch import nn

    def block(a, b, stride):
        return [nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]

    layers = [*block(3, 24, 1), *block(24, 32, 2), *block(32, 48, 1), *block(48, 64, 2), *block(64, 64, 1), *block(64, 96, 2), *block(96, 96, 1), *block(96, 128, 2)]
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.3), nn.Linear(128 * (SIZE // 16) ** 2, 160), nn.ReLU(inplace=True), nn.Linear(160, 23))  # 桁数(なし・1・2) + 十の位 + 一の位


def numbers(out):
    """モデルの出力を [0〜99の確率, 読めない確率] にする。"""
    import torch
    count, tens, units = (v.softmax(1) for v in out.split((3, 10, 10), 1))
    two = count[:, 2:, None] * tens[:, :, None] * units[:, None]
    two[:, 0] = count[:, 1:2] * units  # 1桁。00〜09は使わない
    return torch.cat([two.flatten(1), count[:, :1]], 1)


def plausible(read):
    """番号のない服でも、しわを数字と読むことが1割弱ある。番号のある映像では3割ほど読めるので、少なすぎれば使わない。"""
    if len(read) and (read[:, :NONE].max(axis=1) >= SURE).mean() < WORN:
        read = np.zeros_like(read)
        read[:, NONE] = 1
    return read


def torso(frame, box):
    """人の箱から番号のある胴体を切り出す。腕を広げた人は中央だけを使う。"""
    x1, y1, x2, y2 = box
    h, cx = y2 - y1, (x1 + x2) / 2
    half = min((x2 - x1) / 2, .22 * h)
    crop = frame[max(0, int(y1 + .13 * h)):int(y1 + .5 * h), max(0, int(cx - half)):int(cx + half)]
    return shrink(crop) if min(crop.shape[:2]) >= 12 else np.zeros((SIZE, SIZE, 3), np.uint8)


def shrink(crop):
    """縦横比を保って正方形に収める。"""
    h, w = crop.shape[:2]
    k = SIZE / max(h, w)
    small = cv2.resize(crop, (max(round(w * k), 1), max(round(h * k), 1)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.zeros((SIZE, SIZE, 3), np.uint8)
    y, x = (SIZE - small.shape[0]) // 2, (SIZE - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


class Reader:
    """映像1本分の胴体画像を溜め、最後にまとめて読む。"""

    def __init__(self, weights=WEIGHTS):
        import torch
        self.torch, self.net, self.kept = torch, network().eval(), []
        self.done, self.next = np.zeros((0, 101), np.float32), 256  # 読み終えた分と、次に正規化をやり直す枚数
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.net.to(self.device)

    def add(self, crop):
        """あとで読む画像を預け、その番号を返す。長い映像でもメモリーを使いすぎないよう圧縮しておく。"""
        self.kept.append(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
        return len(self.kept) - 1

    def read(self):
        """預けた順の [番号の確率 x 100, 読めない確率]。撮影中に何度呼んでも、読むのは増えた分だけ。"""
        n = len(self.kept)
        if n >= self.next:
            self.adapt()
            self.done = self.done[:0]
            self.next = max(4 * self.next, 2 * n) if n < 2048 else math.inf  # 2048枚で合わせたら、もう変えない
        self.done = np.concatenate([self.done, *(self._read(self.kept[i:min(i + 256, n)]) for i in range(len(self.done), n, 256))])
        return plausible(self.done.copy())

    def adapt(self, enough=256, most=2048):
        """正規化に使う平均と分散を、この映像のものに置き換える。

        合成画像と実際の映像では画質が違い、そのままではほとんど読めない。正解は要らない。
        """
        if len(self.kept) < enough:
            return
        norms = [m for m in self.net.modules() if isinstance(m, self.torch.nn.BatchNorm2d)]
        for m in norms:
            m.reset_running_stats()
            m.momentum = None  # 全体の平均
            m.train()
        chosen = np.random.default_rng(0).permutation(len(self.kept))[:most]
        for i in range(0, len(chosen) - enough + 1, enough):
            self._read([self.kept[n] for n in chosen[i:i + enough]])
        for m in norms:
            m.eval()

    def _read(self, files):
        x = np.stack([cv2.imdecode(f, cv2.IMREAD_COLOR) for f in files])
        with self.torch.inference_mode():
            out = numbers(self.net(self.torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255 - .5)).cpu().numpy()
        out[:, :10] *= SINGLE
        return out / out.sum(axis=1, keepdims=True)
