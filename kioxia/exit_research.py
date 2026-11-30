"""ギャップ逆張り（特別気配GDの買い・通常GUの売り、損切り2%）の決済方法の比較。

  決済: 引けまで / 利確 +1〜7% の指値 / トレーリング（最も有利な価格から X% 戻したら決済）
  同じ足で利確と損切りの両方に届いた場合: 保守的=損切り、楽観的=利確 の両方を表示
  トレーリングは足が確定した後に最有利価格を更新する（同じ足の中の順序は使わない）

  python3 -m kioxia.exit_research
"""
import warnings

import numpy as np
import pandas as pd

from . import gap_fade_research as G
from .dip_research import load
from .special_quote import classify
from .data import kioxia_intraday

warnings.filterwarnings("ignore")
STOP = 0.02


def trades(k):
    sq, _ = classify(k)
    side = pd.Series(0.0, index=k.index)
    side[(k["gap"] < 0) & sq] = 1.0      # 特別気配GD → 買い
    side[(k["gap"] > 0) & ~sq] = -1.0    # 通常GU → 売り
    return side[side != 0]


def run(k, bars_by_day, side, tp=None, trail=None, optimistic=False):
    out = {}
    for day, s in side.items():
        o, c = k.at[day, "Open"], k.at[day, "Close"]
        bars = bars_by_day.get(day)
        stop = o * (1 - STOP) if s > 0 else o * (1 + STOP)
        take = None if tp is None else (o * (1 + tp) if s > 0 else o * (1 - tp))
        best = o
        px = c
        if bars is not None:
            for i, (_, b) in enumerate(bars.iterrows()):
                bo = o if i == 0 else b["Open"]
                hi, lo = b["High"], b["Low"]
                fav, adv = (hi, lo) if s > 0 else (lo, hi)
                hit_stop = (adv <= stop) if s > 0 else (adv >= stop)
                hit_tp = take is not None and ((fav >= take) if s > 0 else (fav <= take))
                if hit_stop and hit_tp:
                    px = take if optimistic else stop
                    break
                if hit_stop:
                    px = min(stop, bo) if s > 0 else max(stop, bo)
                    break
                if hit_tp:
                    px = max(take, bo) if s > 0 else min(take, bo)
                    break
                if trail is not None:
                    best = max(best, hi) if s > 0 else min(best, lo)
                    new_stop = best * (1 - trail) if s > 0 else best * (1 + trail)
                    stop = max(stop, new_stop) if s > 0 else min(stop, new_stop)
        out[day] = s * (px / o - 1) - G.COST
    return pd.Series(out)


def summarize(r, price):
    m = r.groupby(r.index.to_period("M")).sum()
    return {"件数": len(r), "勝率": f"{(r > 0).mean():.0%}", "平均": f"{r.mean():+.2%}",
            "2025": f"{r.loc[:'2025-12-31'].mean():+.2%}", "2026": f"{r.loc['2026-01-01':].mean():+.2%}",
            "t値": f"{r.mean() / r.std() * np.sqrt(len(r)):.1f}", "最悪月": f"{m.min():+.0%}",
            "千株あたり平均": f"{r.mean() * price * 1000:+,.0f}円"}


def main():
    pd.set_option("display.width", 250)
    k = G.load_daily("285A.T", "2024-12-01")
    price = float(k["Close"].iloc[-1])
    side = trades(k)
    intra = kioxia_intraday()
    byday = dict(tuple(intra.groupby("date")))
    rows = []
    variants = [("引けまで", {})] + [(f"利確{t:.0%}", {"tp": t}) for t in [0.01, 0.02, 0.03, 0.04, 0.05, 0.07]] + \
               [(f"トレーリング{t:.0%}", {"trail": t}) for t in [0.02, 0.03, 0.05]]
    for name, kw in variants:
        for opt in ([False, True] if "tp" in kw else [False]):
            r = run(k, byday, side, optimistic=opt, **kw)
            rows.append({"決済": name + ("（楽観）" if opt else ""), **summarize(r, price)})
    print(f"1時間足・上場来（対象 {len(side)} 回：特別気配GD買い {int((side > 0).sum())}、通常GU売り {int((side < 0).sum())}）")
    print(pd.DataFrame(rows).to_string(index=False))

    _, h5 = load("285A.T", "5m", "60d")
    by5 = dict(tuple(h5.groupby("date")))
    s5 = side[side.index >= h5["date"].min()]
    print(f"\n5分足・直近60日での確認（対象 {len(s5)} 回）")
    rows = []
    for name, kw in variants:
        r1 = run(k, byday, s5, **kw)
        r5 = run(k, by5, s5, **kw)
        rows.append({"決済": name, "1時間足 平均": f"{r1.mean():+.2%}", "5分足 平均": f"{r5.mean():+.2%}",
                     "5分足 勝率": f"{(r5 > 0).mean():.0%}"})
    print(pd.DataFrame(rows).to_string(index=False))

    # 引けまで持った場合の、日中の最大含み益と最終結果の関係
    rows = []
    for day, s in side.items():
        o, c = k.at[day, "Open"], k.at[day, "Close"]
        bars = byday.get(day)
        if bars is None:
            continue
        mfe = (bars["High"].max() / o - 1) if s > 0 else (1 - bars["Low"].min() / o)
        rows.append(dict(mfe=mfe, final=s * (c / o - 1)))
    d = pd.DataFrame(rows)
    print("\n日中の最大含み益と引けの結果（損切りなしで見た場合）")
    for lo, hi in [(0, 0.02), (0.02, 0.04), (0.04, 0.07), (0.07, 1)]:
        x = d[(d.mfe >= lo) & (d.mfe < hi)]
        print(f"  最大含み益 {lo:.0%}〜{hi:.0%}: {len(x)}回, 引けの平均 {x.final.mean():+.2%}, 引けで含み益の{(x.final / x.mfe).clip(-5, 1).median():.0%}を維持（中央値）")


if __name__ == "__main__":
    main()
