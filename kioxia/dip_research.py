"""「強い日（ギャップアップ）の急落後の押し目買い」の検証。

ルール（各日1回まで）
  強い日: 当日始値 / 前日終値 - 1 >= GAP（全日 / 0% / +2% / +4% で比較）
  急落:   それまでの足の高値（始値含む）から DROP% 下げた価格に指値買い（9:05〜14:30）
          ※高値は「その足より前に確定した足」だけで計算（同じ足の中の順序は使わない）
  決済:   引け / 利確+2%・損切り-1.5% / 利確+1%・損切り-0.5%
          同じ足で利確と損切りの両方に届いたら損切り、エントリー足では損切りのみ判定（保守的）
  コスト: 往復0.05%

  python3 -m kioxia.dip_research
"""
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
COST = 0.0005
EXITS = {"引けまで": (None, None), "利確2%/損切1.5%": (0.02, 0.015), "利確1%/損切0.5%": (0.01, 0.005)}
GAPS = {"全日": -1.0, "GU(0%以上)": 0.0, "GU+2%以上": 0.02, "GU+4%以上": 0.04}
DROPS = [0.02, 0.03, 0.04]


def load(ticker, interval, period):
    t = yf.Ticker(ticker)
    d = t.history(period="2y", interval="1d", auto_adjust=False)[["Open", "Close"]]
    d.index = d.index.tz_localize(None).normalize()
    d["prev_close"] = d["Close"].shift()
    h = t.history(period=period, interval=interval, auto_adjust=False)[["Open", "High", "Low", "Close"]].dropna()
    h["date"] = h.index.tz_localize(None).normalize()
    first = h.groupby("date")["Open"].first()
    ratio = (d["Open"].reindex(first.index) / first)
    ratio = ratio.apply(lambda x: np.nan if pd.isna(x) else (1 / round(1 / x) if x < 1 else float(round(x))))
    for c in ["Open", "High", "Low", "Close"]:
        h[c] = h[c] * h["date"].map(ratio)
    return d, h.dropna(subset=["Open"])


def simulate(d, h, drop, gap_min, tp, sl, t_from="09:05", t_to="14:30"):
    trades = []
    for day, bars in h.groupby("date"):
        if day not in d.index or pd.isna(d.at[day, "prev_close"]):
            continue
        o, c, pc = d.at[day, "Open"], d.at[day, "Close"], d.at[day, "prev_close"]
        gap = o / pc - 1
        if gap < gap_min:
            continue
        hs = o
        entry = None
        stop = take = None
        exit_px = None
        for ts, b in bars.iterrows():
            tm = ts.strftime("%H:%M")
            if entry is None:
                if t_from <= tm <= t_to:
                    lvl = hs * (1 - drop)
                    px = b["Open"] if b["Open"] <= lvl else (lvl if b["Low"] <= lvl else None)
                    if px is not None:
                        entry, entry_ts = px, ts
                        if sl:
                            stop, take = entry * (1 - sl), entry * (1 + tp)
                            if b["Low"] <= stop:
                                exit_px = stop
                                break
                hs = max(hs, b["High"])
                continue
            if sl:
                if b["Open"] <= stop:
                    exit_px = b["Open"]; break
                if b["Low"] <= stop:
                    exit_px = stop; break
                if b["Open"] >= take:
                    exit_px = b["Open"]; break
                if b["High"] >= take:
                    exit_px = take; break
        if entry is None:
            continue
        if exit_px is None:
            exit_px = c
        trades.append(dict(date=day, gap=gap, entry_time=entry_ts.strftime("%H:%M"), entry=entry,
                           exit=exit_px, ret=exit_px / entry - 1 - COST, day_oc=c / o - 1))
    return pd.DataFrame(trades)


def summarize(t):
    if t.empty:
        return dict(件数=0)
    r = t["ret"]
    tstat = r.mean() / r.std() * np.sqrt(len(r)) if len(r) > 1 and r.std() > 0 else np.nan
    return dict(件数=len(r), 勝率=f"{(r > 0).mean():.0%}", 平均=f"{r.mean():+.2%}", 中央値=f"{r.median():+.2%}",
                合計=f"{r.sum():+.1%}", t値=f"{tstat:.1f}", 千株あたり平均=f"{r.mean() * t['entry'].mean() * 1000:+,.0f}円")


def grid(d, h, label):
    rows = []
    for gname, g in GAPS.items():
        for drop in DROPS:
            for ename, (tp, sl) in EXITS.items():
                t = simulate(d, h, drop, g, tp, sl)
                rows.append(dict(対象=label, 強い日=gname, 下落幅=f"{drop:.0%}", 決済=ename, **summarize(t)))
    return pd.DataFrame(rows)


def baseline(d, h, gap_min):
    """比較用：同じ日に 9:05 以降の最初の足の始値で買って引けまで（押し目を待たない）。"""
    out = []
    for day, bars in h.groupby("date"):
        if day not in d.index or pd.isna(d.at[day, "prev_close"]):
            continue
        o, c, pc = d.at[day, "Open"], d.at[day, "Close"], d.at[day, "prev_close"]
        if o / pc - 1 < gap_min:
            continue
        b = bars[bars.index.strftime("%H:%M") >= "09:05"]
        if b.empty:
            continue
        out.append(c / b["Open"].iloc[0] - 1 - COST)
    r = pd.Series(out)
    return f"件数{len(r)} 勝率{(r > 0).mean():.0%} 平均{r.mean():+.2%}"


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    d, h5 = load("285A.T", "5m", "60d")
    print(f"キオクシア5分足: {h5['date'].min().date()}〜{h5['date'].max().date()}（{h5['date'].nunique()}日）")
    res = grid(d, h5, "キオクシア5分足")
    print(res.drop(columns="対象").to_string(index=False))
    print("\n比較：押し目を待たずに9:05に買って引けまで")
    for gname, g in GAPS.items():
        print(f"  {gname}: {baseline(d, h5, g)}")

    _, h1 = load("285A.T", "1h", "730d")
    print(f"\nキオクシア1時間足: {h1['date'].min().date()}〜{h1['date'].max().date()}（{h1['date'].nunique()}日）"
          "  ※1時間足のため9時台の足からのみ高値を計算、エントリーは10時以降")
    rows = []
    for gname, g in GAPS.items():
        for drop in DROPS:
            for ename, (tp, sl) in EXITS.items():
                t = simulate(d, h1, drop, g, tp, sl, t_from="10:00", t_to="14:00")
                for half, tt in [("2025", t[t["date"] < "2026-01-01"]), ("2026", t[t["date"] >= "2026-01-01"])]:
                    rows.append(dict(強い日=gname, 下落幅=f"{drop:.0%}", 決済=ename, 期間=half, **summarize(tt)))
    print(pd.DataFrame(rows).to_string(index=False))
    print("比較（1時間足、10時に買って引けまで）:")
    for gname, g in GAPS.items():
        print(f"  {gname}: {baseline_h1(d, h1, g)}")

    others = {"8035.T": "東京エレクトロン", "6857.T": "アドバンテスト", "6920.T": "レーザーテック",
              "6146.T": "ディスコ", "6526.T": "ソシオネクスト", "9984.T": "ソフトバンクG"}
    allrows = []
    for tk, name in others.items():
        do, ho = load(tk, "5m", "60d")
        for gname, g in GAPS.items():
            for drop in DROPS:
                for ename, (tp, sl) in EXITS.items():
                    t = simulate(do, ho, drop, g, tp, sl)
                    t["name"] = name
                    allrows.append((gname, f"{drop:.0%}", ename, t))
    print("\n他の値動きの大きい6銘柄（5分足・直近60日）を合算")
    rows = []
    keys = sorted({(a, b, c) for a, b, c, _ in allrows}, key=lambda k: (list(GAPS).index(k[0]), k[1], list(EXITS).index(k[2])))
    for k in keys:
        t = pd.concat([x for a, b, c, x in allrows if (a, b, c) == k])
        rows.append(dict(強い日=k[0], 下落幅=k[1], 決済=k[2], **summarize(t)))
    print(pd.DataFrame(rows).to_string(index=False))


def baseline_h1(d, h, gap_min):
    out = []
    for day, bars in h.groupby("date"):
        if day not in d.index or pd.isna(d.at[day, "prev_close"]):
            continue
        o, c, pc = d.at[day, "Open"], d.at[day, "Close"], d.at[day, "prev_close"]
        if o / pc - 1 < gap_min:
            continue
        b = bars[bars.index.hour >= 10]
        if b.empty:
            continue
        out.append(c / b["Open"].iloc[0] - 1 - COST)
    r = pd.Series(out)
    return f"件数{len(r)} 勝率{(r > 0).mean():.0%} 平均{r.mean():+.2%}"


if __name__ == "__main__":
    main()
