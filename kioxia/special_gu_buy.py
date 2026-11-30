"""特別気配のギャップアップ（寄付きが前日終値から更新値幅以上の上昇）で寄りに買い、引けで売るルールの検証。

  python3 -m kioxia.special_gu_buy
"""
import warnings

import numpy as np
import pandas as pd

from . import gap_fade_research as G
from .data import kioxia_intraday
from .entry_timing import path_return
from .special_quote import classify

warnings.filterwarnings("ignore")


def evaluate(k, byday=None, stop=None):
    sq, _ = classify(k, k.attrs.get("ticker", "285A.T"))
    days = k.index[(k["gap"] > 0) & sq]
    out = {}
    for d in days:
        o, c = k.at[d, "Open"], k.at[d, "Close"]
        if stop is None or byday is None or d not in byday:
            out[d] = c / o - 1 - G.COST
        else:
            out[d] = path_return(1, o, byday[d], c)  # 損切り2%（entry_timing の STOP）
    return pd.Series(out)


def stats(r, price=None):
    if len(r) < 2:
        return {"件数": len(r)}
    s = {"件数": len(r), "勝率": f"{(r > 0).mean():.0%}", "平均": f"{r.mean():+.2%}", "中央値": f"{r.median():+.2%}",
         "t値": f"{r.mean() / r.std() * np.sqrt(len(r)):.1f}",
         "2025": f"{r.loc[:'2025-12-31'].mean():+.2%}" if (r.index.year == 2025).any() else "–",
         "2026": f"{r.loc['2026-01-01':].mean():+.2%}" if (r.index.year == 2026).any() else "–"}
    if price:
        s["千株あたり平均"] = f"{r.mean() * price * 1000:+,.0f}円"
    return s


def main():
    pd.set_option("display.width", 250)
    k = G.load_daily("285A.T", "2024-12-01")
    k.attrs["ticker"] = "285A.T"
    price = float(k["Close"].iloc[-1])
    byday = dict(tuple(kioxia_intraday().groupby("date")))
    r0 = evaluate(k)
    r2 = evaluate(k, byday, stop=0.02)
    print("キオクシア（上場来）")
    print("  損切りなし :", stats(r0, price))
    print("  損切り2%  :", stats(r2, price))
    q = r0.groupby(r0.index.to_period("Q")).agg(["count", "mean"])
    print("  四半期別（損切りなし）:", {str(p): f"{m:+.1%}({int(n)})" for p, (n, m) in q.iterrows()})
    last = r0.loc["2026-10-01":]
    print("  2026年10月以降の各日:", {str(d.date()): f"{v:+.1%}" for d, v in last.items()})
    # ギャップの大きさ別
    gap = k.loc[r0.index, "gap"]
    for lo, hi in [(0, 0.04), (0.04, 0.07), (0.07, 1)]:
        x = r0[(gap >= lo) & (gap < hi)]
        print(f"  ギャップ {lo:.0%}〜{hi:.0%}:", stats(x))

    print("\n他の国内半導体・値動きの大きい銘柄（2005年〜、損切りなし）")
    for t, n in {"8035.T": "東京エレクトロン", "6857.T": "アドバンテスト", "6920.T": "レーザーテック",
                 "6146.T": "ディスコ", "9984.T": "ソフトバンクG", "6526.T": "ソシオネクスト"}.items():
        d = G.load_daily(t, "2005-01-01")
        d.attrs["ticker"] = t
        r = evaluate(d)
        print(f"  {n:10s}", {**stats(r), "2005-15": f"{r.loc[:'2015'].mean():+.2%}", "2016-26": f"{r.loc['2016':].mean():+.2%}"})


if __name__ == "__main__":
    main()
