"""下落相場・高ボラ時の停止ルールの検証。

  python3 -m kioxia.research_filters

キオクシア（推奨候補：夜間 h1up ＋ 日中リッジ回帰・寄付き前情報のみ）に停止ルールを加えて比較し、
長期データのある東京エレクトロン(8035)でも夜間買いの停止ルールを確認する。
判断に使う情報はすべて、その時点で分かっているものだけ：
  ・夜間の買い（d-1 の引けで建て d の寄りで売る）は d-1 の10時半ごろに判断する
      キオクシア20日線: d-1 の10時の価格 vs d-2 までの終値の20日平均
      SOX 50日/200日線: d-1 の朝までに引けた米国セッションの終値と移動平均
      高ボラ: d-2 までの20日ボラティリティ（年率）
  ・日中の売買は d の朝に判断（高ボラ: d-1 までの20日ボラティリティ）
"""
import warnings

import numpy as np
import pandas as pd

from . import engine as E
from . import strategies as S
from .data import build_features, daily, kioxia_intraday

warnings.filterwarnings("ignore")
PERIODS = {
    "2025年(IS)": ("2025-03-01", "2025-12-31"),
    "2026年1-9月": ("2026-01-01", "2026-09-30"),
    "2026年10-11月": ("2026-10-01", "2026-11-30"),
    "2026年全体(OOS)": ("2026-01-01", "2026-11-30"),
}


def sox_trend_by_tokyo_date(index, n):
    """各東京日付の朝までに引けた米国セッション時点で、SOX終値が n日移動平均を上回っているか。"""
    sox = daily("^SOX")["Close"]
    above = (sox > sox.rolling(n).mean()).astype(float)
    above[sox.rolling(n).mean().isna()] = np.nan
    pos = sox.index.searchsorted(index, side="left") - 1
    vals = np.where(pos >= 0, above.values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=index)


def overnight_filters(f):
    """夜間の買い（pos_on[d]）を許可するかどうか。キーは d（翌日側）で揃える。"""
    ma20_prev = f["close"].rolling(20).mean().shift()          # d-2 までの20日平均（行 d-1 で見る）
    k_above = (f["h1_close"] > ma20_prev).astype(float)        # 行 d-1 の判断
    vol_ann = f["k_vol20"] * np.sqrt(245)                      # 行 d-1：d-2 までのボラ
    sox50 = sox_trend_by_tokyo_date(f.index, 50)               # 行 d-1：d-1 朝までの米国
    sox200 = sox_trend_by_tokyo_date(f.index, 200)
    flt = {
        "なし": pd.Series(1.0, index=f.index),
        "キオクシア20日線より上": k_above,
        "SOX 50日線より上": sox50,
        "SOX 200日線より上": sox200,
        "高ボラ(年率120%超)で停止": (vol_ann <= 1.2).astype(float),
        "高ボラ(年率150%超)で停止": (vol_ann <= 1.5).astype(float),
    }
    # 判断日 d-1 の値を、保有する行 d に移す
    return {k: v.shift().fillna(0) for k, v in flt.items()}


def intraday_filters(f):
    vol_ann = f["k_vol20"] * np.sqrt(245)                      # 行 d：d-1 までのボラ
    return {
        "なし": pd.Series(1.0, index=f.index),
        "高ボラ(年率120%超)で停止": (vol_ann <= 1.2).astype(float),
        "高ボラ(年率150%超)で停止": (vol_ann <= 1.5).astype(float),
    }


def table(results):
    rows = []
    for name, pnl in results.items():
        row = {"ルール": name}
        for lab, (a, b) in PERIODS.items():
            m = E.metrics(pnl.loc[a:b])
            row[lab] = f"{m['total']:+.0%} / {m['sharpe']:.1f} / {m['maxdd']:.0%}"
        rows.append(row)
    return pd.DataFrame(rows)


def kioxia_tests():
    f = build_features()
    intra = kioxia_intraday()
    lev = E.vol_target(f, 0.25)
    base = [c for c in f.columns if c.startswith(("us_", "ov_", "lag_", "k_"))]
    on0, _, _, _ = S.overnight_long(f, cond="h1up")
    _, pid0, en, st = S.ridge_intraday(f, base, alpha=100.0, thr=0.005, min_train=60)
    res_on, res_id, res_comb = {}, {}, {}
    for name, ok in overnight_filters(f).items():
        res_on[name] = E.run("", f, intra, on0 * ok, None, en, None, lev).pnl
    for name, ok in intraday_filters(f).items():
        res_id[name] = E.run("", f, intra, None, pid0 * ok, en, st, lev).pnl
    on_f = overnight_filters(f)
    id_f = intraday_filters(f)
    combos = {
        "停止ルールなし": (on_f["なし"], id_f["なし"]),
        "夜間: キオクシア20日線": (on_f["キオクシア20日線より上"], id_f["なし"]),
        "夜間: SOX 50日線": (on_f["SOX 50日線より上"], id_f["なし"]),
        "夜間: SOX 200日線": (on_f["SOX 200日線より上"], id_f["なし"]),
        "夜間: キオクシア20日線 + 全体: 高ボラ150%で停止": (on_f["キオクシア20日線より上"] * on_f["高ボラ(年率150%超)で停止"],
                                              id_f["高ボラ(年率150%超)で停止"]),
    }
    for name, (okn, oki) in combos.items():
        res_comb[name] = E.run("", f, intra, on0 * okn, pid0 * oki, en, st, lev).pnl
    print("表の見方: 合計 / シャープ / 最大下落（目標ボラ25%・コスト込み）\n")
    print("=== 夜間の買いのみ ===")
    print(table(res_on).to_string(index=False))
    print("\n=== 日中のみ ===")
    print(table(res_id).to_string(index=False))
    print("\n=== 組み合わせ（夜間＋日中） ===")
    print(table(res_comb).to_string(index=False))
    exp = {k: float((v.loc["2026-10-01":] != 0).mean()) for k, v in res_on.items()}
    print("\n夜間の買いが入った日の割合（2026年10-11月）:", {k: f"{v:.0%}" for k, v in exp.items()})
    return res_on, res_id, res_comb


def tel_long_history():
    """東京エレクトロン(8035) 2005年〜：前日の寄り→引けがプラスの日の夜間買い（日足のみで近似）に停止ルール。
    日足しかないため、判断は当日終値で行う近似（キオクシア版より少し有利な仮定）。"""
    import yfinance as yf
    d = yf.Ticker("8035.T").history(start="2004-01-01", auto_adjust=False)
    d.index = d.index.tz_localize(None).normalize()
    d = d[(d["Open"] > 0) & (d["Volume"] > 0)]
    sox = yf.Ticker("^SOX").history(start="2003-01-01", auto_adjust=False)["Close"]
    sox.index = sox.index.tz_localize(None).normalize()
    on_ret = d["Open"].shift(-1) / d["Close"] - 1          # 行 d：d の引け→d+1 の寄り
    strong = d["Close"] > d["Open"]
    ma20 = d["Close"].rolling(20).mean()
    vol = d["Close"].pct_change().rolling(20).std() * np.sqrt(245)
    def sox_above(n):
        a = (sox > sox.rolling(n).mean())
        pos = sox.index.searchsorted(d.index, side="left") - 1  # d の朝までに引けた米国
        return pd.Series(a.values[pos], index=d.index)
    flt = {
        "なし": pd.Series(True, index=d.index),
        "自社20日線より上": d["Close"] > ma20,
        "SOX 50日線より上": sox_above(50),
        "SOX 200日線より上": sox_above(200),
    }
    cost = 2 * E.SLIP + E.CARRY
    lev = (0.25 / vol.shift()).clip(upper=1)                 # 前日までのボラで目標25%
    rows = []
    for name, ok in flt.items():
        pos = (strong & ok).astype(float)
        pnl = (lev * pos * (on_ret - cost)).loc["2005-01-01":].dropna()
        m = E.metrics(pnl)
        yr = pnl.groupby(pnl.index.year).apply(lambda r: (1 + r).prod() - 1)
        rows.append({"ルール": name, "CAGR": f"{m['cagr']:+.1%}", "シャープ": f"{m['sharpe']:.2f}",
                     "最大下落": f"{m['maxdd']:.0%}", "保有日割合": f"{pos.loc['2005':].mean():.0%}",
                     "2008年": f"{yr.get(2008, np.nan):+.0%}", "2018年": f"{yr.get(2018, np.nan):+.0%}",
                     "2022年": f"{yr.get(2022, np.nan):+.0%}", "負けた年数": int((yr < 0).sum())})
    print("\n=== 東京エレクトロン 2005年〜（強い日の夜間買い・目標ボラ25%・コスト込み）===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    kioxia_tests()
    tel_long_history()
