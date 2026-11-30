"""ギャップ逆張り（特別気配GD買い・通常GU売り、損切り2%、引け決済）のエントリー時刻の比較。

  A: 寄付き（寄成）でエントリー
  B: 寄り付いてから15分後（5分足の4本目の始値）でエントリー
  C: 15分待ち、寄付きより有利な価格（買いなら寄付きより安い）になっていればエントリー、そうでなければ見送り
  D: 15分待ち、ルールの方向に動いていれば（買いなら寄付きより高い）エントリー、そうでなければ見送り
  1時間足版: 10時（9時台の終値）エントリーを上場来で比較

  python3 -m kioxia.entry_timing
"""
import warnings

import numpy as np
import pandas as pd

from . import gap_fade_research as G
from .data import kioxia_intraday
from .dip_research import load
from .exit_research import trades

warnings.filterwarnings("ignore")
STOP = 0.02


def path_return(side, entry, bars, close):
    stop = entry * (1 - STOP) if side > 0 else entry * (1 + STOP)
    for i, (_, b) in enumerate(bars.iterrows()):
        o = entry if i == 0 else b["Open"]
        if side > 0 and b["Low"] <= stop:
            return side * (min(stop, o) / entry - 1) - G.COST
        if side < 0 and b["High"] >= stop:
            return side * (max(stop, o) / entry - 1) - G.COST
    return side * (close / entry - 1) - G.COST


def run(k, side, byday, wait_bars):
    out = {m: {} for m in "ABCD"}
    for day, s in side.items():
        bars = byday.get(day)
        if bars is None or len(bars) <= wait_bars:
            continue
        o, c = k.at[day, "Open"], k.at[day, "Close"]
        out["A"][day] = path_return(s, o, bars, c)
        later = bars.iloc[wait_bars:]
        e = later["Open"].iloc[0]
        # 待っている間に損切り水準まで逆行していた日も、B は15分後の価格でそのまま入る
        rb = path_return(s, e, later, c)
        out["B"][day] = rb
        better = (e < o) if s > 0 else (e > o)
        out["C"][day] = rb if better else 0.0
        out["D"][day] = rb if not better else 0.0
    return {m: pd.Series(v) for m, v in out.items()}


def show(res, price, label):
    print(label)
    names = {"A": "寄付きで入る", "B": "待ってから必ず入る", "C": "待って、寄りより有利なら入る", "D": "待って、方向が合っていれば入る"}
    for m, r in res.items():
        traded = r[r != 0]
        print(f"  {names[m]:16s} 取引 {len(traded):3d}回  1回平均 {traded.mean():+.2%}  1日あたり平均 {r.mean():+.2%}"
              f"  勝率 {(traded > 0).mean():.0%}  千株あたり1日平均 {r.mean() * price * 1000:+,.0f}円")


def main():
    k = G.load_daily("285A.T", "2024-12-01")
    price = float(k["Close"].iloc[-1])
    side = trades(k)
    _, h5 = load("285A.T", "5m", "60d")
    s5 = side[side.index >= h5["date"].min()]
    show(run(k, s5, dict(tuple(h5.groupby("date"))), 3), price,
         f"5分足・直近60日（対象 {len(s5)} 回）：寄り付きから15分後と比較")
    intra = kioxia_intraday()
    show(run(k, side, dict(tuple(intra.groupby("date"))), 1), price,
         f"1時間足・上場来（対象 {len(side)} 回）：10時と比較（15分より長く待つ場合の参考）")
    for y in ["2025", "2026"]:
        sy = side[side.index.year == int(y)]
        show(run(k, sy, dict(tuple(intra.groupby("date"))), 1), price, f"  └ {y}年")


if __name__ == "__main__":
    main()
