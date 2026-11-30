"""ギャップ逆張り（GUなら寄りで売り→引けで買い戻し、GDなら寄りで買い→引けで売り）の検証。

  python3 -m kioxia.gap_fade_research
寄付き・引けとも板寄せ（寄成・引成）で約定する前提。コストは往復0.05%（保守的）。
"""
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from .data import kioxia_intraday

warnings.filterwarnings("ignore")
COST = 0.0005
THRESH = [0.0, 0.01, 0.02, 0.04]


def load_daily(t, start="2000-01-01"):
    d = yf.Ticker(t).history(start=start, auto_adjust=False)[["Open", "High", "Low", "Close"]]
    d.index = d.index.tz_localize(None).normalize()
    d = d[(d["Open"] > 0) & (d["Close"] > 0)]
    d["prev_close"] = d["Close"].shift()
    d["gap"] = d["Open"] / d["prev_close"] - 1
    d["oc"] = d["Close"] / d["Open"] - 1
    return d.dropna()


def fade(d, thr, side="both"):
    pos = np.where(d["gap"] >= thr if thr > 0 else d["gap"] > 0, -1.0, 0.0)
    pos = np.where((d["gap"] <= -thr) if thr > 0 else (d["gap"] < 0), 1.0, pos)
    pos = pd.Series(pos, index=d.index)
    if side == "short":
        pos = pos.clip(upper=0)
    elif side == "long":
        pos = pos.clip(lower=0)
    r = pos * d["oc"] - (pos != 0) * COST
    return r[pos != 0]


def stats(r, price=None):
    if len(r) < 2:
        return dict(件数=len(r))
    t = r.mean() / r.std() * np.sqrt(len(r))
    eq = (1 + r).cumprod()
    out = dict(件数=len(r), 勝率=f"{(r > 0).mean():.0%}", 平均=f"{r.mean():+.2%}", t値=f"{t:.1f}",
               合計=f"{r.sum():+.0%}", 最大連続損=f"{(eq / eq.cummax() - 1).min():.0%}")
    if price:
        out["千株あたり平均"] = f"{r.mean() * price * 1000:+,.0f}円"
    return out


def with_stop(d, intra, thr, stop):
    """1時間足で損切り（建値から stop% 逆行したら決済）。同じ足の中の順序は不明なので触れたら損切り。"""
    g = dict(tuple(intra.groupby("date")))
    out = {}
    for day, row in d.iterrows():
        gap = row["gap"]
        if thr > 0 and abs(gap) < thr or gap == 0:
            continue
        side = -1 if gap > 0 else 1
        o = row["Open"]
        px = row["Close"]
        bars = g.get(day)
        if bars is not None:
            lvl = o * (1 + stop) if side < 0 else o * (1 - stop)
            for _, b in bars.iterrows():
                if side < 0 and b["High"] >= lvl:
                    px = max(lvl, b["Open"]); break
                if side > 0 and b["Low"] <= lvl:
                    px = min(lvl, b["Open"]); break
        out[day] = side * (px / o - 1) - COST
    return pd.Series(out)


def main():
    pd.set_option("display.width", 250)
    k = load_daily("285A.T", "2024-12-01")
    price = float(k["Close"].iloc[-1])
    print(f"キオクシア 日足 {k.index[0].date()}〜{k.index[-1].date()}（{len(k)}日） 千株あたりは現在値{price:,.0f}円で換算")
    rows = []
    for thr in THRESH:
        for side, lab in [("both", "両方"), ("short", "GU売りのみ"), ("long", "GD買いのみ")]:
            r = fade(k, thr, side)
            for per, rr in [("全期間", r), ("2025", r.loc[:"2025-12-31"]), ("2026", r.loc["2026-01-01":])]:
                rows.append(dict(ギャップ=f"{thr:.0%}以上", 売買=lab, 期間=per, **stats(rr, price)))
    print(pd.DataFrame(rows).to_string(index=False))

    r = fade(k, 0.0)
    q = r.groupby(r.index.to_period("Q")).agg(["count", "mean", "sum"])
    print("\n四半期別（ギャップの大小を問わず両方向）"); print(q.round(4).to_string())
    m = r.loc["2026-06-01":].groupby(r.loc["2026-06-01":].index.to_period("M")).agg(["count", "mean", "sum"])
    print("\n直近の月別"); print(m.round(4).to_string())
    # 寄付き前の米国株と組み合わせ：GUかつ米国半導体も大幅高の日など
    intra = kioxia_intraday()
    print("\n損切りあり（1時間足、建値から逆行で決済）両方向")
    for thr in [0.0, 0.02]:
        for st in [0.02, 0.03, 0.05]:
            rs = with_stop(k, intra, thr, st)
            print(f"  ギャップ{thr:.0%}以上 損切り{st:.0%}: ", stats(rs, price))

    print("\n=== 他の銘柄（2005年〜、両方向・ギャップ0%以上と2%以上）===")
    rows = []
    for t, n in {"8035.T": "東京エレクトロン", "6857.T": "アドバンテスト", "6920.T": "レーザーテック",
                 "6146.T": "ディスコ", "9984.T": "ソフトバンクG", "^N225": "日経平均",
                 "MU": "マイクロン(米)", "000660.KS": "SKハイニックス"}.items():
        d = load_daily(t, "2005-01-01")
        for thr in [0.0, 0.02]:
            r = fade(d, thr)
            rows.append(dict(銘柄=n, ギャップ=f"{thr:.0%}以上", **stats(r),
                             **{"2005-15平均": f"{r.loc[:'2015'].mean():+.2%}", "2016-26平均": f"{r.loc['2016':].mean():+.2%}"}))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
