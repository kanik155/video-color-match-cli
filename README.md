# video-color-match

撮影中に少しずつ明るさが変わる映像や、つなぎ目で色味が変わる複数のクリップを補正する Python のコマンドラインツールです。

カメラの前を人が通ると、画面全体の平均色が変わります。そこで隣り合うフレームを比べ、動きの少ない領域から色の変化を推定します。カメラが大きく動く映像や、意図的な照明の変化がある場面では、補正結果を個別に確認してください。

## 補正効果を試す

Python 3.12 以降と、`libx264` が使える FFmpeg が必要です。以下は macOS / Linux の例です。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

[テスト](tests/test_synthetic.py) がカラーバーを少しずつ明るくした動画を作成し、補正前後の全フレームを読み取ります。手元の映像は不要です。

| 5秒のテスト映像（320 × 240、24 fps） | 補正前 | 補正後 |
| --- | ---: | ---: |
| フレーム数 | 120 | 120 |
| フレームごとの平均輝度の最大値と最小値の差（0〜255） | 41.54 | 5.07 |

この数値は合成した映像1本での実測例です。テストでは、全フレームが残り、平均輝度の変動幅が半分未満になることを確認します。

## 手元の映像を補正する

```sh
# 1本の中で徐々に変わる色や明るさを補正
python sequence_color_match.py -o output.mp4 input.mp4

# 参照画像に合わせて補正
python sequence_color_match.py -o output.mp4 --ref-image first_frame.png input.mp4

# 複数クリップの色味をそろえて結合
python sequence_color_match.py -o merged.mp4 clip1.mp4 clip2.mp4 clip3.mp4

# オプションの一覧
python sequence_color_match.py --help
```

## 処理の流れ

1. [補正処理](video_color_match.py) で動きの少ない領域を抽出し、フレームごとに色の統計を取ります。
2. 単一動画では、時間方向に補正量を平滑化してから FFmpeg で出力します。冒頭は色の変化に素早く追従するように平滑化の強さを調整します。
3. 複数のクリップでは、先頭のクリップを基準に Lab 色空間で色を合わせます。[つなぎ目を検査](validate_sequence_parts.py) し、結合後に動画全体の明るさの変化を補正します。
