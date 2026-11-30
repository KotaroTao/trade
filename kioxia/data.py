"""データ取得（Yahoo Finance）とキャッシュ、キオクシア日次特徴量テーブルの作成。

時刻の扱い（未来情報の混入防止）
  東京の取引日 D について、寄付き(9:00)前に分かる情報だけを「寄付き前特徴量」とする。
  ・米国株: 前営業日 prev の大引け後〜D の寄付き前に引けた米国セッションの累積騰落率
            = close(米国日付 < D の最終日) / close(米国日付 < prev の最終日) - 1
  ・日経先物/ドル円: D 8:00 JST 時点（その前に始まった1時間足の終値）と prev 15:00 JST 時点の比
  ・韓国株/国内半導体株: prev 当日の騰落率（キオクシアと同じ時間帯なので1日遅れの情報）
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KIOXIA = "285A.T"
US = {"SNDK": "sndk", "MU": "mu", "WDC": "wdc", "^SOX": "sox", "NVDA": "nvda", "QQQ": "qqq"}
KR = {"005930.KS": "samsung", "000660.KS": "hynix"}
JP = {"8035.T": "tel", "6857.T": "advantest", "^N225": "n225"}
FUT = {"NIY=F": "nk_fut", "JPY=X": "usdjpy"}


_REFRESHED: set = set()  # 同じプロセス内では1回だけ再取得する


def _fetch(ticker: str, interval: str, refresh: bool = False) -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    f = DATA_DIR / f"{ticker.replace('^', '_').replace('=', '_')}_{interval}.pkl"
    key = (ticker, interval)
    if f.exists() and (not refresh or key in _REFRESHED):
        return pd.read_pickle(f)
    t = yf.Ticker(ticker)
    last_err = None
    for attempt in range(4):  # Yahoo の一時的なエラーに備えて再試行
        try:
            if interval == "1d":
                df = t.history(start="2024-06-01", interval="1d", auto_adjust=False)
            else:
                df = t.history(period="730d", interval=interval, auto_adjust=False)
            if len(df):
                break
        except Exception as e:
            last_err = e
        time.sleep(3 * (attempt + 1))
    else:
        if f.exists():
            print(f"warning: {ticker} {interval} の取得に失敗、キャッシュを使用: {last_err}")
            return pd.read_pickle(f)
        raise RuntimeError(f"{ticker} {interval} の取得に失敗: {last_err}")
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_pickle(f)
    _REFRESHED.add(key)
    return df


def daily(ticker: str, refresh=False) -> pd.DataFrame:
    """分割調整済み日足。Yahoo 日足の欠損（SNDK 分割後など）は1時間足の最終足で補完。"""
    d = _fetch(ticker, "1d", refresh).copy()
    d.index = d.index.tz_localize(None).normalize()
    d = d[~d.index.duplicated(keep="last")]
    if ticker in FUT:
        return d.dropna(subset=["Close"])
    # 日足の欠損値・欠損日（SNDK の分割後など）を1時間足から補完
    h = _fetch(ticker, "1h", refresh)
    hd = h.groupby(h.index.tz_localize(None).normalize()).agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
        Volume=("Volume", "sum"))
    hd = hd[hd.index >= d.index.min()]
    d = d.combine_first(hd)
    return d.dropna(subset=["Close"])


def kioxia_intraday(refresh=False) -> pd.DataFrame:
    """キオクシア1時間足（日足と同じ分割調整に揃える）。列 date を付与。"""
    d = daily(KIOXIA, refresh)
    h = _fetch(KIOXIA, "1h", refresh).copy()
    h["date"] = h.index.tz_localize(None).normalize()
    first_open = h.groupby("date")["Open"].first()
    ratio = (d["Open"].reindex(first_open.index) / first_open)
    # 分割倍率（整数またはその逆数）に丸める
    ratio = ratio.apply(lambda x: np.nan if pd.isna(x) else (1 / round(1 / x) if x < 1 else float(round(x))))
    for c in ["Open", "High", "Low", "Close"]:
        h[c] = h[c] * h["date"].map(ratio)
    h["Volume"] = h["Volume"] / h["date"].map(ratio)
    return h.dropna(subset=["Open"])


def _value_at(h: pd.DataFrame, ts_jst: pd.Timestamp) -> float:
    """ts_jst より前に始まった1時間足の終値。"""
    idx = h.index.tz_convert("Asia/Tokyo")
    pos = idx.searchsorted(ts_jst, side="left") - 1
    return h["Close"].iloc[pos] if pos >= 0 else np.nan


def build_features(refresh=False, asof=None) -> pd.DataFrame:
    """asof（東京の日付）を指定すると、その日の行がまだ無くても追加して寄付き前特徴量を計算する。"""
    k = daily(KIOXIA, refresh)
    if asof is not None:
        asof = pd.Timestamp(asof).normalize()
        k = k[k.index <= asof]
        if asof not in k.index:
            k.loc[asof] = np.nan
    intra = kioxia_intraday(refresh)
    df = pd.DataFrame(index=k.index)
    df["open"], df["high"], df["low"], df["close"], df["volume"] = k["Open"], k["High"], k["Low"], k["Close"], k["Volume"]
    df["prev_close"] = df["close"].shift()
    dates = df.index
    prev = pd.Series(dates, index=dates).shift()

    # 米国株：prev の大引け後に引けた米国セッションの累積騰落率
    for t, name in US.items():
        c = daily(t, refresh)["Close"]
        cd = c.index
        def last_before(x):
            p = cd.searchsorted(x, side="left") - 1
            return c.iloc[p] if p >= 0 else np.nan
        cur = np.array([last_before(d) for d in dates])
        prv = np.array([last_before(p) if pd.notna(p) else np.nan for p in prev])
        df[f"us_{name}"] = cur / prv - 1

    # 先物・為替：D 8:00 JST と prev 15:00 JST
    for t, name in FUT.items():
        h = _fetch(t, "1h", refresh)
        cur = [_value_at(h, pd.Timestamp(d).tz_localize("Asia/Tokyo") + pd.Timedelta(hours=8)) for d in dates]
        prv = [_value_at(h, pd.Timestamp(p).tz_localize("Asia/Tokyo") + pd.Timedelta(hours=15)) if pd.notna(p) else np.nan
               for p in prev]
        df[f"ov_{name}"] = np.array(cur) / np.array(prv) - 1

    # 韓国・国内株：prev 当日の騰落率（1日遅れ）
    for t, name in {**KR, **JP}.items():
        c = daily(t, refresh)["Close"]
        r = c.pct_change()
        df[f"lag_{name}"] = prev.map(r).values

    # キオクシア自身（prev までの情報）
    ret = df["close"].pct_change()
    df["k_ret1"] = ret.shift()                       # 前日騰落率
    df["k_mom5"] = df["close"].pct_change(5).shift()
    df["k_mom20"] = df["close"].pct_change(20).shift()
    df["k_ma20dev"] = (df["close"] / df["close"].rolling(20).mean() - 1).shift()
    df["k_vol20"] = ret.rolling(20).std().shift()
    df["k_range1"] = ((df["high"] - df["low"]) / df["prev_close"]).shift()
    df["k_volratio"] = (df["volume"] / df["volume"].rolling(20).mean()).shift()
    df["k_oc1"] = (df["close"] / df["open"] - 1).shift()  # 前日の寄り引け

    # 寄付き時点で分かる情報
    df["gap"] = df["open"] / df["prev_close"] - 1
    # 9時台の足（9:00-10:00）
    g = intra.groupby("date")
    first = g.first()
    h1 = intra[intra.index.hour == 9].groupby("date")
    df["h1_close"] = h1["Close"].last().reindex(df.index)
    df["h1_high"] = h1["High"].max().reindex(df.index)
    df["h1_low"] = h1["Low"].min().reindex(df.index)
    df["h1_ret"] = df["h1_close"] / df["open"] - 1

    # 目的変数
    df["y_oc"] = df["close"] / df["open"] - 1            # 寄り→引け
    df["y_h1c"] = df["close"] / df["h1_close"] - 1       # 10時→引け
    df["y_cc"] = ret                                     # 前日引け→当日引け
    df["y_co_next"] = df["open"].shift(-1) / df["close"] - 1  # 当日引け→翌日寄り（持ち越し）
    return df


if __name__ == "__main__":
    import sys
    f = build_features(refresh="--refresh" in sys.argv)
    f.to_pickle(DATA_DIR / "features.pkl")
    pd.set_option("display.width", 250)
    print(f.shape, f.index.min().date(), f.index.max().date())
    print(f.loc["2025-03-01":].isna().sum()[lambda s: s > 0])
    print(f.tail(3).T)
