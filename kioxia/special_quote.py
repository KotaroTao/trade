"""特別気配（寄付きが前日終値から更新値幅を超える）日とそれ以外での、ギャップ逆張りの成績比較。

特別気配の判定（近似）
  東証の更新値幅（制限値幅の10分の1）を、分割前は未調整の株価に戻して適用し、
  |始値 - 前日終値| >= 更新値幅 なら「特別気配で寄った日」とみなす。
  直近30日は1分足の最初の約定時刻（9:00より後なら寄付きが遅れた＝特別気配）で検証する。

  python3 -m kioxia.special_quote
"""
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from . import gap_fade_research as G
from .data import kioxia_intraday

warnings.filterwarnings("ignore")
# (基準値段の上限, 更新値幅)  東証の制限値幅表の10分の1
BANDS = [(100, 5), (200, 5), (500, 8), (700, 10), (1000, 15), (1500, 30), (2000, 40), (3000, 50),
         (5000, 70), (7000, 100), (10000, 150), (15000, 300), (20000, 400), (30000, 500),
         (50000, 700), (70000, 1000), (100000, 1500), (150000, 3000)]


def update_width(price):
    for upper, w in BANDS:
        if price < upper:
            return w
    return 4000


def classify(k, ticker="285A.T"):
    splits = yf.Ticker(ticker).splits
    factor = pd.Series(1.0, index=k.index)
    for ts, ratio in splits.items():
        d = pd.Timestamp(ts).tz_localize(None).normalize()
        factor[k.index < d] *= ratio            # 分割前は未調整価格に戻す
    pc_raw = k["prev_close"] * factor.shift().fillna(factor)
    open_raw = k["Open"] * factor
    width = pc_raw.map(update_width)
    return (open_raw - pc_raw).abs() >= width - 1e-9, width / pc_raw


def first_trade_times(ticker="285A.T"):
    t = yf.Ticker(ticker)
    frames = []
    end = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    for i in range(5):
        e = end - pd.Timedelta(days=7 * i)
        s = e - pd.Timedelta(days=7)
        try:
            frames.append(t.history(start=s.strftime("%Y-%m-%d"), end=e.strftime("%Y-%m-%d"), interval="1m"))
        except Exception:
            pass
    m = pd.concat(frames).sort_index()
    m = m[~m.index.duplicated() & (m["Volume"] > 0)]
    return m.groupby(pd.Index(m.index.tz_localize(None).normalize()))["Open"].apply(lambda g: g.index[0].strftime("%H:%M"))


def main():
    pd.set_option("display.width", 250)
    k = G.load_daily("285A.T", "2024-12-01")
    intra = kioxia_intraday()
    sq, wpct = classify(k)
    k["special"] = sq
    print(f"特別気配で寄った日（近似）: {int(sq.sum())}日 / {len(sq)}日（更新値幅は前日終値の {wpct.min():.1%}〜{wpct.max():.1%}）")

    ft = first_trade_times()
    chk = pd.DataFrame({"最初の約定": ft, "判定": sq.reindex(ft.index), "ギャップ": k["gap"].reindex(ft.index)})
    chk["寄り遅れ"] = chk["最初の約定"] > "09:00"
    print("\n直近の検証（1分足の最初の約定時刻）")
    print(chk.assign(ギャップ=chk["ギャップ"].map(lambda x: f"{x:+.1%}")).to_string())
    print(f"一致率: {(chk['寄り遅れ'] == chk['判定']).mean():.0%}")

    rows = []
    variants = {"損切りなし": G.fade(k, 0.0), "損切り2%": G.with_stop(k, intra, 0.0, 0.02)}
    for vname, r in variants.items():
        for lab, mask in [("特別気配", True), ("通常", False)]:
            days = k.index[k["special"] == mask]
            rr = r[r.index.isin(days)]
            for side, s in [("両方", rr), ("GU売り", rr[k.loc[rr.index, "gap"] > 0]), ("GD買い", rr[k.loc[rr.index, "gap"] < 0])]:
                for per, x in [("全期間", s), ("2025", s.loc[:"2025-12-31"]), ("2026", s.loc["2026-01-01":])]:
                    rows.append(dict(損切り=vname, 寄付き=lab, 売買=side, 期間=per, **G.stats(x, float(k["Close"].iloc[-1]))))
    print()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
