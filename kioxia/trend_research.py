"""ゼロから設計：多期間トレンドフォロー＋ボラティリティ調整（設定は文献の標準値のまま、最適化しない）。

ルール（事前に固定）
  シグナル: 過去 21・63・126・252 営業日（約1・3・6・12か月）の騰落率の符号の平均 s ∈ [-1, 1]
            （データが足りない期間は使える期間だけで平均、最低2期間）
  ポジション: 買いのみ版 = s > 0 なら買い（強さ max(s,0) に比例）、s <= 0 なら持たない
              売買両方版 = s に比例して買い/売り
  取引額: 過去60営業日のボラティリティから年率25%目標（最大1倍＝現物の範囲）
  売買: 週1回（週最後の営業日の終値で判断し、翌営業日の寄付きで売買）
  コスト: 片道0.1%（保守的）。売りポジションは年2%の貸株料
参考文献: Moskowitz, Ooi, Pedersen (2012) "Time Series Momentum" ほか

  python3 -m kioxia.trend_research
"""
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
UNIVERSE = {
    "MU": "マイクロン", "WDC": "WDC", "^SOX": "SOX指数", "000660.KS": "SKハイニックス",
    "005930.KS": "サムスン", "8035.T": "東京エレクトロン", "6857.T": "アドバンテスト",
    "6920.T": "レーザーテック", "285A.T": "キオクシア",
}
HORIZONS = [21, 63, 126, 252]
TARGET = 0.25
COST = 0.001
SHORT_FEE = 0.02 / 245
CRASHES = {"ITバブル崩壊 2000/3-2002/9": ("2000-03-01", "2002-09-30"),
           "金融危機 2007/10-2009/3": ("2007-10-01", "2009-03-31"),
           "メモリー不況 2018/6-2019/1": ("2018-06-01", "2019-01-31"),
           "半導体安 2022/1-2022/10": ("2022-01-01", "2022-10-31")}


def load(t):
    d = yf.Ticker(t).history(start="1997-01-01", auto_adjust=True)
    d.index = d.index.tz_localize(None).normalize()
    d = d[(d["Open"] > 0) & (d["Close"] > 0)][["Open", "Close"]].copy()
    # 未調整の株式分割（1日で3倍超/3分の1未満の変化）を検出し、それ以前の価格を補正
    r = d["Close"] / d["Close"].shift()
    for dt in r.index[(r > 3) | (r < 1 / 3)]:
        k = round(r[dt]) if r[dt] > 1 else 1 / round(1 / r[dt])
        d.loc[d.index < dt, ["Open", "Close"]] *= k
    return d


def signal(close):
    sigs = []
    for h in HORIZONS:
        r = close / close.shift(h) - 1
        sigs.append(np.sign(r))
    S = pd.concat(sigs, axis=1)
    cnt = S.notna().sum(axis=1)
    s = S.mean(axis=1)
    s[cnt < 2] = np.nan
    return s


def backtest(d, mode="long", target=TARGET, weekly=True):
    c, o = d["Close"], d["Open"]
    s = signal(c)
    vol = c.pct_change().rolling(60, min_periods=40).std() * np.sqrt(245)
    lev = (target / vol).clip(upper=1.0)
    raw = s.clip(lower=0) if mode == "long" else s
    if mode == "bh":
        raw = pd.Series(1.0, index=c.index).where(vol.notna())
    want = (raw * lev)
    if weekly:  # 週最後の営業日の値だけ採用
        wk = c.index.to_period("W")
        last = pd.Series(c.index, index=c.index).groupby(wk).transform("max") == c.index
        want = want.where(last).ffill()
    # 判断は終値、売買は翌営業日の寄付き：寄付きまでは旧ポジション、寄付き以降は新ポジション
    pos_new = want.shift(1).fillna(0)          # d の寄付きで切り替えたポジション
    pos_old = pos_new.shift(1).fillna(0)
    r_on = o / c.shift(1) - 1                  # 前日引け→寄付き
    r_id = c / o - 1                           # 寄付き→引け
    pnl = pos_old * r_on + pos_new * r_id - (pos_new - pos_old).abs() * COST
    pnl -= pos_new.clip(upper=0).abs() * SHORT_FEE
    return pnl.where(vol.notna() & s.notna()).dropna(), pos_new


def metrics(p):
    if len(p) < 20 or p.std() == 0:
        return dict(cagr=np.nan, sharpe=np.nan, maxdd=np.nan)
    eq = (1 + p).cumprod()
    yrs = len(p) / 245
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, sharpe=p.mean() / p.std() * np.sqrt(245),
                maxdd=(eq / eq.cummax() - 1).min())


def period_ret(p, a, b):
    q = p.loc[a:b]
    return (1 + q).prod() - 1 if len(q) else np.nan


def main():
    data = {t: load(t) for t in UNIVERSE}
    rows, crash_rows, pnls = [], [], {}
    for t, name in UNIVERSE.items():
        d = data[t]
        res = {m: backtest(d, m)[0] for m in ["bh", "long", "ls"]}
        raw_bh = d["Close"].pct_change().loc[res["bh"].index]
        pnls[name] = res
        for lab, p in [("買い持ち(全額)", raw_bh), ("買い持ち(ボラ調整)", res["bh"]),
                       ("トレンド買いのみ", res["long"]), ("トレンド売買両方", res["ls"])]:
            m = metrics(p)
            rows.append(dict(銘柄=name, 開始=p.index[0].year, 方法=lab, 年率=m["cagr"], シャープ=m["sharpe"], 最大下落=m["maxdd"]))
        for cname, (a, b) in CRASHES.items():
            if res["bh"].index[0] > pd.Timestamp(a):
                continue
            crash_rows.append(dict(銘柄=name, 局面=cname, 株価=period_ret(d["Close"].pct_change(), a, b),
                                   買い持ちボラ調整=period_ret(res["bh"], a, b),
                                   トレンド買いのみ=period_ret(res["long"], a, b),
                                   トレンド売買両方=period_ret(res["ls"], a, b)))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    fmt = {"年率": "{:+.1%}", "シャープ": "{:.2f}", "最大下落": "{:.0%}"}
    out = df.copy()
    for k, f in fmt.items():
        out[k] = out[k].map(lambda x: f.format(x) if pd.notna(x) else "–")
    print("=== 銘柄別（コスト込み、片道0.1%）===")
    print(out.to_string(index=False))
    cr = pd.DataFrame(crash_rows)
    for k in ["株価", "買い持ちボラ調整", "トレンド買いのみ", "トレンド売買両方"]:
        cr[k] = cr[k].map(lambda x: f"{x:+.0%}" if pd.notna(x) else "–")
    print("\n=== 暴落局面での成績 ===")
    print(cr.to_string(index=False))
    # 銘柄横断の要約（キオクシア除く、長期8銘柄）
    sm = df[df["銘柄"] != "キオクシア"].groupby("方法")[["シャープ", "最大下落"]].median()
    print("\n=== キオクシア以外8銘柄の中央値 ===")
    print(sm.to_string(float_format=lambda x: f"{x:.2f}"))
    # 等ウェイト・ポートフォリオ（各銘柄の買いのみトレンド）
    port = {}
    for m in ["bh", "long", "ls"]:
        P = pd.concat({n: pnls[n][m] for n in pnls}, axis=1).loc["2000-01-01":]
        port[m] = P.mean(axis=1, skipna=True)
    print("\n=== 9銘柄 等ウェイト（2000年〜、各銘柄ボラ25%調整を平均）===")
    for m, lab in [("bh", "買い持ち"), ("long", "トレンド買いのみ"), ("ls", "トレンド売買両方")]:
        mm = metrics(port[m])
        yr = port[m].groupby(port[m].index.year).apply(lambda r: (1 + r).prod() - 1)
        print(f"{lab:10s} 年率 {mm['cagr']:+.1%} シャープ {mm['sharpe']:.2f} 最大下落 {mm['maxdd']:.0%} "
              f"負けた年 {int((yr < 0).sum())}/{len(yr)}  2008 {yr.get(2008):+.0%} 2022 {yr.get(2022):+.0%}")
    return df, pnls, data


if __name__ == "__main__":
    main()
