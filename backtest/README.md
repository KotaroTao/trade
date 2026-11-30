# SNDK → キオクシア 乖離デイトレード バックテスト

`sndk_kioxia_gap.py` : サンディスク(SNDK)の前日騰落率をキオクシア(285A.T)の前日終値に掛けた理論価格から
±3%乖離したら逆張りで売買（損切り -3% / 利確 +5% / 大引け決済）。詳細ルール・約定仮定はスクリプト冒頭参照。

```bash
pip install yfinance pandas
python3 backtest/sndk_kioxia_gap.py                 # 1日に何度でも（乖離中は決済後すぐ再エントリー）
python3 backtest/sndk_kioxia_gap.py --rearm         # 再エントリーはバンド内に戻ってから
python3 backtest/sndk_kioxia_gap.py --single        # 1日1回
python3 backtest/sndk_kioxia_gap.py --mode follow   # 順張り
python3 backtest/sndk_kioxia_gap.py --interval 5m --start 2026-10-05   # 5分足（直近60日のみ）
```

`results/` にトレード明細（2026-05-29〜2026-11-30, 1時間足, コストなし）。
