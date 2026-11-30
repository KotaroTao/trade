# trade

キオクシア(285A) の売買戦略の検証と、売買シグナルの公開ページ。

- 公開ページ: https://kotarotao.github.io/trade/ （GitHub Pages、`docs/`）
- シグナル生成: `kioxia/live.py`（GitHub Actions `.github/workflows/kioxia-signals.yml` が平日に自動実行）
- 戦略の検証: `kioxia/REPORT.md`、`kioxia/research.py`、`backtest/`

投資助言ではありません。検証目的の自動計算結果です。

## シグナルの更新スケジュール（平日・JST）

| 時刻 | 処理 | 内容 |
|---|---|---|
| 8:10（予備 8:35） | `morning` | 日中の売買方向（寄成で建て→引成で決済）と目安株数 |
| 10:35（予備 12:20） | `midday` | 9時台が上昇なら夜間買い（引成で買い→翌日寄成で売り） |
| 17:00 | `evening` | 仮想売買の結果を記録 |

GitHub の定期実行は数分〜数十分遅れることがあります。結果は `docs/data/signals.json` にコミットされます。

## 初回の設定

1. このブランチを `main` にマージする（定期実行は既定ブランチでのみ動きます）
2. Settings → Pages → Build and deployment で「Deploy from a branch」、Branch を `main`、フォルダを `/docs` にして保存
3. （任意）スマホに通知したい場合: [ntfy](https://ntfy.sh/) アプリで推測されにくいトピック名を購読し、
   Settings → Secrets and variables → Actions に `NTFY_TOPIC` としてそのトピック名を登録
   （ntfy の公開トピックは名前を知っていれば誰でも読めます）
4. Actions タブで `kioxia-signals` を「Run workflow」から手動実行して動作確認できます

## ローカルでの実行

```bash
pip install -r requirements.txt
python3 -m kioxia.live morning            # 当日の朝シグナル
python3 -m kioxia.live midday             # 夜間シグナル（9時台確定後）
python3 -m kioxia.live evening            # 結果の記録
python3 -m kioxia.live morning --backfill 20   # 直近20営業日を事後計算で埋める
```
