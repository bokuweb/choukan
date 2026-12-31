"""撮影しながらの解析。

ブラウザーから少しずつ届く録画をファイルに書き足し、書きかけのファイルを先頭から読んで解析する。
集計は軌跡のつなぎ直しからやり直すので時間がかかる。映像を読む処理を待たせないよう、別のプロセスで行う。
"""
import io
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import pipeline as pl

SILENT = 120.0         # 秒。これだけ録画が届かなければ、撮影は終わったとみなす
PAUSE = 2.0            # 秒。集計と集計の間隔
RATES = ((1, .1), (3, .2), (8, .34), (1e9, .5))  # 遅れが何秒未満なら、人とボールを何秒おきに探すか
RESOLUTION = 640       # 検出器に渡す大きさ。録画済みの映像(768)より小さくして間に合わせる


class Growing(io.BufferedIOBase):
    """書き足されていくファイル。読む側は、続きが届くまで待つ。"""

    def __init__(self, path):
        super().__init__()
        self.writer, self.reader = open(path, "wb"), open(path, "rb")
        self.size, self.at, self.parts, self.ended, self.begun = 0, 0, 0, False, None
        self.more = threading.Condition()

    def push(self, n, data):
        """n番目の断片を書き足す。通信のやり直しで同じものが届いたら捨てる。"""
        with self.more:
            if self.ended:
                raise ValueError("撮影は終わっています")
            if n > self.parts:
                raise ValueError("録画の途中が抜けています")
            if n == self.parts:
                self.begun = self.begun or time.monotonic()
                self.writer.write(data)
                self.writer.flush()
                self.size, self.parts = self.size + len(data), n + 1
                self.more.notify_all()

    def finish(self):
        with self.more:
            self.ended = True
            self.writer.close()
            self.more.notify_all()

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, n=-1):
        with self.more:
            if not self.more.wait_for(lambda: self.ended or 0 <= n <= self.size - self.at, SILENT):
                self.ended = True
                self.writer.close()
            self.reader.seek(self.at)
            data = self.reader.read(n)
            self.at += len(data)
            return data

    def seek(self, offset, whence=0):
        with self.more:
            if whence == 2 and not self.ended:
                return -1  # 全体の長さはまだ分からない
            self.at = offset + (0, self.at, self.size)[whence]
            return self.at


def prepare():
    """検出器は読み込みと最初の1回に時間がかかるので、撮影の前に済ませておく。"""
    detect = pl.RFDETRDetector("", resolution=RESOLUTION)
    detect(np.zeros((720, 1280, 3), np.uint8))
    return detect


def opened(source):
    # 何もしないと、MP4では目次を作るためにファイルの終わりまで読もうとし、撮影が終わるまで始まらない
    name = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    before = os.environ.get(name)
    os.environ[name] = "fflags;+ignidx"
    try:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [])
    finally:
        os.environ.pop(name) if before is None else os.environ.update({name: before})
    if not cap.isOpened():
        raise ValueError("録画を読めませんでした")
    return cap


def report(snapshot, half, before):
    """別のプロセスで動かす。before: 前回の集計の軌跡"""
    result = pl.compile(*snapshot)
    result["tracks"] = pl.keep_teams(result["tracks"], before)
    return result, pl.derive(result, half)


def follow(source, H, half, size, publish, detect):
    """source を読み終わるまで解析し、集計ができるたびに publish(結果, スタッツなど, 読んだ秒数) を呼ぶ。"""
    cap = opened(source)
    got = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if got != tuple(map(int, size)):
        raise ValueError(f"位置合わせのときと映像の大きさが違います（{got[0]}x{got[1]}）。端末の向きを変えずに撮ってください")
    look = pl.Analyzer(detect, H, half, size, pl.frame_rate(cap))
    done, failed, before = threading.Event(), [], []

    def update(pool):
        nonlocal before
        t = look.t
        result, found = pool.submit(report, look.snapshot(), half, before).result()
        before = result["tracks"]
        publish(result, found, t)

    def reports(pool):
        try:
            while not done.wait(PAUSE):
                if look.seen:
                    update(pool)
        except Exception as e:
            failed.append(e)

    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:
        side = threading.Thread(target=reports, args=(pool,), daemon=True)
        side.start()
        try:
            while not failed and cap.grab():
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                late = time.monotonic() - source.begun - t
                look.fps = 1 / next(gap for limit, gap in RATES if late < limit)
                look.add(t, lambda: cap.retrieve()[1])
        finally:
            done.set()
            side.join()
        if failed:
            raise failed[0]
        look.finish()
        update(pool)
