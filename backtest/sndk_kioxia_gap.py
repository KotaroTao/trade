"""
サンディスク(SNDK)の前日騰落率をキオクシア(285A.T)に当てはめた「理論価格」からの
乖離を使うデイトレード戦略のバックテスト。

ルール
  理論価格 F = キオクシア前日終値 × (1 + SNDK直近営業日の騰落率)
  乖離 = キオクシア株価 / F - 1
  mode="revert"  (既定): 乖離 <= -3% で買い / >= +3% で売り（理論価格への回帰を狙う）
  mode="follow"        : 乖離 >= +3% で買い / <= -3% で売り（乖離方向へ順張り）
  建玉後: 建値から -3% で損切り、+5% で利確、どちらも未成立なら大引け(終値)で決済
  決済後も同じ日に条件を満たせば再エントリー（--single で1日1回まで）。
  --rearm を付けると、一度±3%の内側に戻ってから再度超えた場合のみ再エントリー。
 SNDKに新しい営業日がない日（米国休場明け等）は見送り。

約定の仮定
  ・寄付きで既に±3%を超えていれば始値で約定、ザラ場で到達した場合は閾値価格で約定（指値想定）
  ・同じ足の中で損切りと利確の両方に届いた場合は損切りを優先（保守的）
  ・エントリーした足の中では、エントリー後に損切り水準まで動いたかは判別できないため、
    その足の安値/高値が損切り水準に届いていれば損切りとみなす（保守的）
  ・手数料・スリッページ・貸株料は含まない（cost 引数で往復コストを指定可）
"""
import argparse
import sys

import numpy as np
import pandas as pd
import yfinance as yf

KIOXIA = "285A.T"
SNDK = "SNDK"


def load_sndk_daily(start: str) -> pd.Series:
    t = yf.Ticker(SNDK)
    d = t.history(start=start, interval="1d", auto_adjust=False)["Close"]
    d.index = d.index.tz_localize(None).normalize()
    # 2026-11-20 の 8:1 分割以降、Yahoo の日足に欠損があるため 1時間足の最終足終値で補完
    h = t.history(start=start, interval="1h", auto_adjust=False)["Close"].dropna()
    h_last = h.groupby(h.index.tz_localize(None).normalize()).last()
    s = d.combine_first(h_last)
    s = s.where(s.notna(), h_last.reindex(s.index))
    return s.dropna().sort_index()


def load_kioxia(start: str, interval: str):
    t = yf.Ticker(KIOXIA)
    daily = t.history(start=start, interval="1d", auto_adjust=False)[["Open", "High", "Low", "Close"]]
    daily.index = daily.index.tz_localize(None).normalize()
    daily = daily.dropna()
    intra = t.history(start=start, interval=interval, auto_adjust=False)[["Open", "High", "Low", "Close"]].dropna()
    intra["date"] = intra.index.tz_localize(None).normalize()
    # 日足（分割調整済み）と分足の単位を揃える：寄付き（日足Open）と最初の足のOpenの比で日ごとにスケール
    first_open = intra.groupby("date")["Open"].first()
    scale = (daily["Open"] / first_open).reindex(first_open.index)
    # 比率が 1 または分割倍率付近になる想定。丸めて分割倍率のみ適用（寄付きの微差でずらさない）
    scale = scale.apply(lambda x: 1 / round(1 / x) if x < 1 else round(x) if pd.notna(x) else np.nan)
    intra[["Open", "High", "Low", "Close"]] = intra[["Open", "High", "Low", "Close"]].mul(
        intra["date"].map(scale), axis=0)
    return daily, intra


def backtest(daily, intra, sndk, start_bt, end_bt=None, thr=0.03, sl=0.03, tp=0.05,
             mode="revert", cost=0.0, multi=True, rearm=False):
    sndk_ret = sndk.pct_change()
    days = daily.index[(daily.index >= pd.Timestamp(start_bt))]
    if end_bt:
        days = days[days <= pd.Timestamp(end_bt)]
    groups = {d: g for d, g in intra.groupby("date")}
    trades = []
    last_us_used = None
    for d in days:
        pos = daily.index.get_loc(d)
        if pos == 0 or d not in groups:
            continue
        prev_close = daily["Close"].iloc[pos - 1]
        # 東京の当日朝までに引けている直近のSNDK営業日（米国日付 < 東京日付）
        us_prior = sndk_ret.index[sndk_ret.index < d]
        if len(us_prior) == 0:
            continue
        us_day = us_prior[-1]
        if us_day == last_us_used:  # 米国休場で新しい情報がない
            continue
        last_us_used = us_day
        r = sndk_ret.loc[us_day]
        if pd.isna(r):
            continue
        fair = prev_close * (1 + r)
        up, dn = fair * (1 + thr), fair * (1 - thr)
        bars = groups[d]
        day_open, day_close = daily.loc[d, "Open"], daily.loc[d, "Close"]

        base = dict(date=d.date(), sndk_us_date=us_day.date(), sndk_ret=r, prev_close=prev_close,
                    fair=fair, open_dev=day_open / fair - 1)
        n_before = len(trades)
        side = 0
        armed = True
        for i, (ts, b) in enumerate(bars.iterrows()):
            o = day_open if i == 0 else b["Open"]
            if side == 0:
                if not armed:  # rearm=True: 一度バンド内に戻るまで再エントリーしない
                    if dn < b["Close"] < up or (b["Low"] > dn and b["High"] < up):
                        armed = True
                    continue
                hit_up = b["High"] >= up
                hit_dn = b["Low"] <= dn
                if not (hit_up or hit_dn):
                    continue
                if o >= up:
                    trig, px = "up", o
                elif o <= dn:
                    trig, px = "dn", o
                elif hit_up and hit_dn:  # 同一足で両方 → 始値に近い方を先とみなす
                    trig, px = ("up", up) if (up - o) <= (o - dn) else ("dn", dn)
                elif hit_up:
                    trig, px = "up", up
                else:
                    trig, px = "dn", dn
                if mode == "revert":
                    side = -1 if trig == "up" else 1
                else:
                    side = 1 if trig == "up" else -1
                entry, entry_ts, first = px, ts, True
                stop = entry * (1 - sl) if side == 1 else entry * (1 + sl)
                take = entry * (1 + tp) if side == 1 else entry * (1 - tp)
            else:
                first = False
            # 決済判定（エントリー足を含む）
            exit_px = reason = None
            if side == 1:
                if not first and o <= stop:
                    exit_px, reason = o, "stop(gap)"
                elif b["Low"] <= stop:
                    exit_px, reason = stop, "stop"
                elif not first and o >= take:
                    exit_px, reason = o, "take(gap)"
                elif not first and b["High"] >= take:
                    exit_px, reason = take, "take"
                elif first and b["Close"] >= take:  # エントリー足で終値が利確水準超え → 利確とみなす
                    exit_px, reason = take, "take"
            else:
                if not first and o >= stop:
                    exit_px, reason = o, "stop(gap)"
                elif b["High"] >= stop:
                    exit_px, reason = stop, "stop"
                elif not first and o <= take:
                    exit_px, reason = o, "take(gap)"
                elif not first and b["Low"] <= take:
                    exit_px, reason = take, "take"
                elif first and b["Close"] <= take:
                    exit_px, reason = take, "take"
            if exit_px is not None:
                trades.append(dict(base, side=side, entry_time=entry_ts.strftime("%H:%M"), entry=entry,
                                   exit_time=ts.strftime("%H:%M"), exit=exit_px, reason=reason,
                                   ret=side * (exit_px / entry - 1) - cost))
                side = 0
                if not multi:
                    break
                armed = not rearm
        if side != 0:  # 大引けで決済
            trades.append(dict(base, side=side, entry_time=entry_ts.strftime("%H:%M"), entry=entry,
                               exit_time="15:30", exit=day_close, reason="close",
                               ret=side * (day_close / entry - 1) - cost))
        if len(trades) == n_before:
            trades.append(dict(base, side=0))
    return pd.DataFrame(trades)


def summarize(df: pd.DataFrame, label: str) -> str:
    t = df[df["side"] != 0]
    n_days = df["date"].nunique()
    if t.empty:
        return f"[{label}] 対象日 {n_days} 日 / トレードなし"
    wins = t[t["ret"] > 0]
    losses = t[t["ret"] <= 0]
    eq = (1 + t["ret"]).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    pf = wins["ret"].sum() / -losses["ret"].sum() if len(losses) and losses["ret"].sum() != 0 else np.inf
    lines = [
        f"[{label}] 期間 {df['date'].min()} 〜 {df['date'].max()}  対象日 {n_days} 日",
        f"  トレード数 {len(t)} (買い {int((t.side == 1).sum())} / 売り {int((t.side == -1).sum())})",
        f"  勝率 {len(wins) / len(t):.1%}  平均損益 {t['ret'].mean():+.2%}  平均利益 {wins['ret'].mean() if len(wins) else 0:+.2%}  平均損失 {losses['ret'].mean() if len(losses) else 0:+.2%}",
        f"  合計(単利) {t['ret'].sum():+.1%}  複利 {eq.iloc[-1] - 1:+.1%}  最大DD {dd:.1%}  PF {pf:.2f}",
        "  決済理由: " + ", ".join(f"{k} {v}" for k, v in t["reason"].value_counts().items()),
        "  方向別: " + ", ".join(
            f"{'買い' if s == 1 else '売り'} 件数{len(g)} 勝率{(g.ret > 0).mean():.0%} 合計{g.ret.sum():+.1%}"
            for s, g in t.groupby("side")),
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-05-29", help="バックテスト開始日")
    ap.add_argument("--end", default=None)
    ap.add_argument("--interval", default="1h", help="1h（約2年分）/ 5m（直近60日）")
    ap.add_argument("--mode", default="revert", choices=["revert", "follow"])
    ap.add_argument("--thr", type=float, default=0.03)
    ap.add_argument("--sl", type=float, default=0.03)
    ap.add_argument("--tp", type=float, default=0.05)
    ap.add_argument("--cost", type=float, default=0.0, help="往復コスト（例 0.001 = 0.1%%）")
    ap.add_argument("--single", action="store_true", help="1日1トレードまで")
    ap.add_argument("--rearm", action="store_true", help="再エントリーはバンド内に戻ってから")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    data_start = (pd.Timestamp(a.start) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    if a.interval == "5m":
        intra_start = (pd.Timestamp.today() - pd.Timedelta(days=59)).strftime("%Y-%m-%d")
    else:
        intra_start = data_start
    sndk = load_sndk_daily(data_start)
    daily, _ = load_kioxia(data_start, "1d")
    _, intra = load_kioxia(intra_start, a.interval)
    df = backtest(daily, intra, sndk, a.start, a.end, a.thr, a.sl, a.tp, a.mode, a.cost,
                  multi=not a.single, rearm=a.rearm)
    print(summarize(df, f"mode={a.mode} interval={a.interval} " + ("single" if a.single else "multi" + ("+rearm" if a.rearm else ""))))
    if a.csv:
        df.to_csv(a.csv, index=False)


if __name__ == "__main__":
    sys.exit(main())
