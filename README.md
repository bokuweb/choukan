# choukan

固定カメラのバスケ映像をコート平面に変換し、選手の動きを俯瞰で見るローカルアプリ。LLMは使いません。

```bash
uv run app.py 動画.mp4
```

http://localhost:8765 を開き、次の順に操作します。

1. 「コートの位置合わせ」で、コート図の目印と映像の同じ場所を4点以上対応づける（FIBA 28×15m）
2. 「解析する」を押す
3. 選手の点を押すと、最も近い相手との距離と速さが出る。「支配エリア」で、各地点に最も近い選手のチームを塗り分ける
4. 審判やコーチ、チーム分けの誤りは、表の「チーム」で直す

検出器はRF-DETR Nano（初回に約370MBの重みを取得）と、モデル不要の動き検出（動作確認用）です。
位置合わせと結果は `data/` に保存されます。

## 精度の確認

```bash
uv run fetch_samples.py
```

```bash
uv run evaluate.py rfdetr S1T1
```

正解データと比べ、検出率、位置誤差、ID切替の回数を出します。クリップは S1T1、S3T4（調整に使用）と S2T4、S5T4（確認用）です。

## 制約

- カメラが動く映像、レンズの歪みが強い映像には未対応
- ボール、シュート、背番号は未対応
- 選手が交錯すると番号が入れ替わることがある

参考にした実装: [pitch-replay](https://github.com/Sujar-Henry/pitch-replay)（MIT。検出解像度、軌跡の連結、支配エリアの考え方）

検証データ: [TrackID3x3](https://github.com/open-starlab/TrackID3x3)（Yamada et al., CC BY 4.0）
