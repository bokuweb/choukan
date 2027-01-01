"""選んだ場面だけをつないだ動画を作る。音は入れない。"""
import av
import cv2
import numpy as np

WIDE = 1280  # px。送りやすい大きさに縮める


def cut(path, clips, out, rate=30, wide=WIDE):
    """clips [(始まり, 終わり)] を順につなぎ、H.264のMP4にする。映っている場面が1つもなければ ValueError。"""
    count = 0
    with av.open(str(path)) as src, av.open(str(out), "w", options={"movflags": "faststart"}) as dst:
        video = src.streams.video[0]
        video.codec_context.thread_type = "AUTO"
        stream = None
        for start, end in clips:
            src.seek(max(int(start / video.time_base), 0), stream=video, backward=True)
            due = start
            for frame in src.decode(video):
                if frame.time is None or frame.time < start - .5 / rate:
                    continue
                if frame.time >= end:
                    break
                if frame.time < due - .5 / rate:
                    continue  # 60コマ/秒などの映像は間引く
                turn = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
                across = frame.height if turn % 2 else frame.width
                scale = min(wide / across, 1)
                w, h = (round(n * scale / 2) * 2 for n in (frame.width, frame.height))
                image = frame.to_ndarray(format="bgr24", width=w, height=h)
                if turn:  # 端末を縦や逆さにして撮った映像
                    image = np.ascontiguousarray(np.rot90(image, turn))
                if stream is None:
                    stream = dst.add_stream("libx264", rate=rate, options={"preset": "veryfast", "crf": "23"})
                    stream.height, stream.width = image.shape[:2]
                    stream.pix_fmt = "yuv420p"
                elif image.shape[:2] != (stream.height, stream.width):
                    image = cv2.resize(image, (stream.width, stream.height))
                # コマが抜けた映像でも、時間の流れは変えない
                while due <= frame.time + .5 / rate:
                    dst.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
                    count += 1
                    due += 1 / rate
        if stream is None:
            raise ValueError("選んだ場面が映像にありません")
        dst.mux(stream.encode())
    return count / rate
