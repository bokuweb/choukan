"""検証用にTrackID3x3 (CC BY 4.0) の屋内クリップ4本と正解データを取得する（約9MB）。"""
from pathlib import Path
from urllib.request import urlretrieve

GIT = "https://raw.githubusercontent.com/open-starlab/TrackID3x3/HEAD/ground_truth/Indoor"
CLIPS = {
    # 調整に使ったもの
    "S1T1_pre": "1ONVOjVBPmNdpQWQ_9WJCNYte__4NJ5Ol", "S3T4_pre": "1sRF-LZZG9VbPIh7SOTXearyrrzA9B-eg",
    # 調整に使っていない確認用
    "S2T4_pre": "1JdBjM7KkGX2rcMgpN5kOwE-05b_CZNZb", "S5T4_post": "1AWmAqb1kR-81cgynY-wwCSQMmVU4ory-",
}

out = Path("samples/trackid3x3")
out.mkdir(parents=True, exist_ok=True)
for name, drive in CLIPS.items():
    clip = name.split("_")[0]
    urlretrieve(f"https://drive.usercontent.google.com/download?id={drive}&export=download&confirm=t", out / f"{clip}.mp4")
    urlretrieve(f"{GIT}/MOT/basket_{name}.txt", out / f"{clip}.mot.txt")
    urlretrieve(f"{GIT}/transformed_MOT/basket_{name}_color.txt", out / f"{clip}.court.txt")
