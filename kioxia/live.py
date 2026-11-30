"""キオクシア(285A) 売買シグナルの生成と記録（仮想売買）。

  python3 -m kioxia.live morning   # 8時台：日中の売買方向（寄成で建て、引成で決済）
  python3 -m kioxia.live midday    # 10時半ごろ：夜間の買いの有無（引成で買い、翌日寄成で売り）
  python3 -m kioxia.live evening   # 大引け後：結果を記録
  オプション: --date YYYY-MM-DD（過去日の再計算・テスト用）  --backfill N（直近N営業日を事後計算で埋める）

ルール（kioxia/REPORT.md の推奨候補。日中の予測は寄付き前の情報だけを使う版）
  日中：リッジ回帰で「寄り→引け」を予測し、+0.5%超なら買い、-0.5%未満なら売り、それ以外は見送り
  夜間：9時台（寄り→10時）が上昇した日は、引けで買い→翌日寄付きで売り
  取引額：前日までの20日ボラティリティから、年率25%（または50%）目標で資金に対する比率を決める（最大1倍）
結果は docs/data/signals.json に保存し、docs/index.html が表示する。
"""
import argparse
import json
import math
import os
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import build_features, kioxia_intraday

warnings.filterwarnings("ignore")
JST = timezone(timedelta(hours=9))
OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "signals.json"
ALPHA = 100.0
THR = 0.005
SLIP = 0.0005          # 片道
CAPITAL = 10_000_000   # 目安株数の計算用（資金1,000万円あたり）
LOT = 100


def now_jst():
    return datetime.now(JST)


def is_trading_day(d: pd.Timestamp) -> bool:
    import jpholiday
    if d.weekday() >= 5:
        return False
    if (d.month, d.day) in [(12, 31), (1, 1), (1, 2), (1, 3)]:
        return False
    return not jpholiday.is_holiday(d.date())


def load_store():
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {"records": []}


def save_store(store):
    store["updated"] = now_jst().isoformat(timespec="seconds")
    store["records"].sort(key=lambda r: r["date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(store, ensure_ascii=False, indent=1))


def get_record(store, date_str):
    for r in store["records"]:
        if r["date"] == date_str:
            return r
    r = {"date": date_str}
    store["records"].append(r)
    return r


def feature_cols(f):
    return [c for c in f.columns if c.startswith(("us_", "ov_", "lag_", "k_"))]


def predict(f: pd.DataFrame, d: pd.Timestamp) -> float:
    """d より前のデータだけで学習したリッジ回帰で、d の寄り→引けを予測。"""
    cols = feature_cols(f)
    X, y = f[cols].astype(float), f["y_oc"]
    tr = (f.index < d) & y.notna()
    Xt, yt = X[tr], y[tr]
    mu, sd = Xt.mean(), Xt.std().replace(0, 1)
    Z = ((Xt - mu) / sd).fillna(0).values
    ym = yt.mean()
    coef = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T @ (yt.values - ym))
    z = ((X.loc[d] - mu) / sd).fillna(0).values
    return float(ym + z @ coef)


def sizing(f, d, price):
    vol_ann = float(f.at[d, "k_vol20"]) * math.sqrt(245)
    out = {"vol_ann": round(vol_ann, 4)}
    for tv in (25, 50):
        lev = min(tv / 100 / vol_ann, 1.0)
        shares = int(CAPITAL * lev // (price * LOT)) * LOT
        out[f"lev{tv}"] = round(lev, 4)
        out[f"shares{tv}"] = shares
    return out


def morning(d: pd.Timestamp, store, backfill=False):
    f = build_features(refresh=True, asof=d)
    pred = predict(f, d)
    direction = 1 if pred > THR else (-1 if pred < -THR else 0)
    prev_close = float(f.at[d, "prev_close"])
    r = get_record(store, d.strftime("%Y-%m-%d"))
    r["morning"] = {
        "generated_at": now_jst().isoformat(timespec="seconds"),
        "pred": round(pred, 5),
        "direction": direction,
        "prev_close": prev_close,
        "drivers": {k: (None if pd.isna(f.at[d, k]) else round(float(f.at[d, k]), 4))
                    for k in ["us_sndk", "us_mu", "us_sox", "us_nvda", "ov_nk_fut", "ov_usdjpy"]},
        **sizing(f, d, prev_close),
    }
    if backfill:
        r["backfill"] = True
    return r


def midday(d: pd.Timestamp, store, backfill=False):
    intra = kioxia_intraday(refresh=True)
    bars = intra[intra["date"] == d]
    if bars.empty or not (bars.index.hour >= 10).any():
        print("9時台の足がまだ確定していません")
        return None
    first = bars[bars.index.hour == 9]
    open_ = float(first["Open"].iloc[0])
    h1_close = float(first["Close"].iloc[-1])
    h1_ret = h1_close / open_ - 1
    r = get_record(store, d.strftime("%Y-%m-%d"))
    r["midday"] = {
        "generated_at": now_jst().isoformat(timespec="seconds"),
        "open": open_, "h1_close": h1_close, "h1_ret": round(h1_ret, 5),
        "overnight": 1 if h1_ret > 0 else 0,
    }
    if backfill:
        r["backfill"] = True
    return r


def evening(store):
    """日足から結果を埋める（日中：寄り→引け、夜間：引け→翌日寄り）。"""
    f = build_features(refresh=True)
    dates = list(f.index)
    for r in store["records"]:
        d = pd.Timestamp(r["date"])
        if d not in f.index or pd.isna(f.at[d, "close"]):
            continue
        res = r.setdefault("result", {})
        o, c = float(f.at[d, "open"]), float(f.at[d, "close"])
        res.update(open=o, close=c, oc=round(c / o - 1, 5))
        m = r.get("morning")
        if m:
            dr = m["direction"]
            res["intraday_ret"] = round(dr * (c / o - 1) - (2 * SLIP if dr else 0), 5)
            res["intraday_pnl100"] = round(dr * (c - o) * LOT - (2 * SLIP * o * LOT if dr else 0))
        md = r.get("midday")
        i = dates.index(d)
        if md and i + 1 < len(dates) and not pd.isna(f.at[dates[i + 1], "open"]):
            nxt = float(f.at[dates[i + 1], "open"])
            on = md["overnight"]
            res["next_open"] = nxt
            res["overnight_ret"] = round(on * (nxt / c - 1) - (2 * SLIP if on else 0), 5)
            res["overnight_pnl100"] = round(on * (nxt - c) * LOT - (2 * SLIP * c * LOT if on else 0))


def notify(text):
    """環境変数 NTFY_TOPIC があれば ntfy.sh にプッシュ通知（任意）。"""
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=text.encode("utf-8"), method="POST")
    try:
        urllib.request.urlopen(req, timeout=10)
    except Exception as e:  # 通知の失敗でシグナル更新を止めない
        print("notify failed:", e)


def describe_morning(r):
    m = r["morning"]
    act = {1: "買い", -1: "売り", 0: "見送り"}[m["direction"]]
    s = f"{r['date']} 日中シグナル: {act}（予測 {m['pred']:+.2%}）"
    if m["direction"]:
        s += f" 寄成で建て→引成で決済 / 目安 {m['shares25']}〜{m['shares50']}株（資金1,000万円あたり）"
    return s


def describe_midday(r):
    md = r["midday"]
    act = "引成で買い→翌日寄成で売り" if md["overnight"] else "夜間は持たない"
    return f"{r['date']} 夜間シグナル: {act}（9時台 {md['h1_ret']:+.2%}）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["morning", "midday", "evening"])
    ap.add_argument("--date", default=None)
    ap.add_argument("--backfill", type=int, default=0)
    a = ap.parse_args()
    store = load_store()
    today = pd.Timestamp(a.date) if a.date else pd.Timestamp(now_jst().date())

    if a.backfill:
        days = [d for d in pd.bdate_range(end=today, periods=a.backfill * 2) if is_trading_day(d)][-a.backfill:]
        for d in days:
            if "morning" not in get_record(store, d.strftime("%Y-%m-%d")):
                morning(d, store, backfill=True)
            midday(d, store, backfill=True)
        evening(store)
        save_store(store)
        print(f"backfilled {len(days)} days")
        return

    if not is_trading_day(today):
        print(f"{today.date()} は休場日")
        return
    if a.phase == "morning":
        rec = get_record(store, today.strftime("%Y-%m-%d"))
        if "morning" in rec and not a.date:
            print("本日の朝シグナルは作成済み"); return
        r = morning(today, store)
        msg = describe_morning(r)
    elif a.phase == "midday":
        rec = get_record(store, today.strftime("%Y-%m-%d"))
        if "midday" in rec and not a.date:
            print("本日の夜間シグナルは作成済み"); return
        r = midday(today, store)
        if r is None:
            return
        msg = describe_midday(r)
    else:
        evening(store)
        msg = None
    save_store(store)
    if msg:
        print(msg)
        notify(msg)


if __name__ == "__main__":
    main()
