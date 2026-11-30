"""戦略探索：2025年(IS)でパラメータを選び、2026年(OOS)で検証する。

  python3 -m kioxia.research            # 結果を表示し、data/research_results.pkl に保存
"""
import itertools
import warnings

import numpy as np
import pandas as pd

from . import strategies as S
from .data import DATA_DIR, build_features, kioxia_intraday
from .engine import metrics, run, vol_target

warnings.filterwarnings("ignore")
IS = ("2025-03-01", "2025-12-31")
OOS = ("2026-01-01", "2026-11-30")
TARGET_VOL = 0.25


def grid(fn, **params):
    keys = list(params)
    for vals in itertools.product(*params.values()):
        kw = dict(zip(keys, vals))
        yield kw, fn


def candidates(f):
    feats = [c for c in f.columns if c.startswith(("us_", "ov_", "lag_", "k_"))] + ["gap"]
    fam = {
        "D1 米国半導体の逆張り(寄り→引け)": list(grid(S.fade_us, thr=[0.0, 0.005, 0.01, 0.02], stop=[None, 0.03, 0.05])),
        "D2 ギャップ残差の逆張り": list(grid(S.fade_gap_resid, thr=[0.0, 0.01, 0.02, 0.03], stop=[None, 0.03, 0.05])),
        "D3 元ルール(SNDK乖離・寄りで判定)": list(grid(S.sndk_gap_fade, thr=[0.02, 0.03, 0.04], stop=[None, 0.03])),
        "D4 9時台の値動き(10時→引け)": list(grid(S.first_hour, thr=[0.0, 0.01, 0.02], mode=["follow", "revert"], stop=[None, 0.03])),
        "D5 リッジ回帰(寄り→引け)": [({"feats": feats, "alpha": a, "thr": t, "min_train": 60}, S.ridge_intraday)
                                for a in [10.0, 100.0] for t in [0.0, 0.005]],
        "N1 夜間のみ買い": list(grid(S.overnight_long, cond=[None, "strong", "h1up"])),
        "W1 移動平均トレンド": list(grid(S.ma_trend, fast=[3, 5, 10], slow=[10, 20, 40], short=[False, True])),
        "W2 高値ブレイク": list(grid(S.breakout, n=[10, 20, 40], short=[False, True])),
        "B 買い持ち": [({}, S.buy_hold)],
    }
    return fam


def evaluate(f, intra, kw, fn, lev):
    on, pid, entry, stop = fn(f, **kw)
    res = run(fn.__name__, f, intra, on, pid, entry, stop, lev)
    out = {}
    for lab, (a, b) in {"IS": IS, "OOS": OOS}.items():
        p = res.pnl.loc[a:b]
        m = metrics(p)
        out.update({f"{lab}_{k}": v for k, v in m.items()})
        on_s = (on if on is not None else pd.Series(0, index=f.index)).loc[a:b]
        id_s = (pid if pid is not None else pd.Series(0, index=f.index)).loc[a:b]
        out[f"{lab}_trades"] = int((on_s.diff().fillna(on_s).abs() > 0).sum() + (id_s != 0).sum())
    return out, res


def label(kw):
    return ", ".join(f"{k}={v}" for k, v in kw.items() if k not in ("feats", "min_train"))


def main():
    f = build_features()
    intra = kioxia_intraday()
    lev = vol_target(f, TARGET_VOL)
    rows, series = [], {}
    for fam, cands in candidates(f).items():
        for kw, fn in cands:
            m, res = evaluate(f, intra, kw, fn, lev)
            rows.append(dict(family=fam, params=label(kw), **m))
            series[(fam, label(kw))] = res.pnl
    df = pd.DataFrame(rows)
    df.to_pickle(DATA_DIR / "research_results.pkl")
    pd.to_pickle(series, DATA_DIR / "research_series.pkl")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    print(f"建玉はボラティリティ調整（年率{TARGET_VOL:.0%}目標・最大1倍）、コスト込み")
    print("\n=== 各ファミリーで IS シャープ最大のパラメータ → OOS 成績 ===")
    best = df.loc[df.groupby("family", sort=False)["IS_sharpe"].idxmax()]
    cols = ["family", "params", "IS_sharpe", "IS_total", "IS_maxdd", "OOS_sharpe", "OOS_total", "OOS_maxdd", "OOS_trades"]
    print(best[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n=== パラメータ頑健性（ファミリー内の全設定）===")
    rob = df.groupby("family", sort=False).agg(
        設定数=("params", "count"),
        IS_sharpe中央値=("IS_sharpe", "median"),
        OOS_sharpe中央値=("OOS_sharpe", "median"),
        OOSプラス割合=("OOS_sharpe", lambda s: (s > 0).mean()),
    )
    print(rob.to_string(float_format=lambda x: f"{x:.2f}"))
    return df


if __name__ == "__main__":
    main()
