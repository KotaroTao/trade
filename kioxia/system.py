"""推奨候補システム（検証用）とレポート用の図・表の作成。

  夜間：その日の9時台（寄り→10時）が上昇した日だけ、引けで買い→翌日寄付きで売る
  日中：リッジ回帰（寄付き前の米国半導体株・日経先物・ドル円・韓国株・キオクシア自身＋寄付きギャップ）で
        寄り→引けを予測し、予測が ±0.5% を超えたらその方向に寄りで建て、引けで決済
  建玉：前日までの20日ボラティリティから年率25%目標で調整（最大1倍）

  python3 -m kioxia.system      # 成績表示と docs/kioxia_equity.png の作成
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import strategies as S
from .data import build_features, kioxia_intraday

warnings.filterwarnings("ignore")
PERIODS = {"IS(2025/3-12)": ("2025-03-01", "2025-12-31"), "OOS(2026/1-11)": ("2026-01-01", "2026-11-30")}
DOCS = Path(__file__).resolve().parent.parent / "docs"


def system_positions(f, alpha=100.0, thr=0.005):
    feats = [c for c in f.columns if c.startswith(("us_", "ov_", "lag_", "k_"))] + ["gap"]
    return S.combine(S.overnight_long(f, cond="h1up"),
                     S.ridge_intraday(f, feats, alpha=alpha, thr=thr, min_train=60))


def main():
    f = build_features()
    intra = kioxia_intraday()
    series = {}
    for tv in [0.25, 0.4, 0.5]:
        on, pid, en, st = system_positions(f)
        series[f"推奨候補(目標ボラ{tv:.0%})"] = E.run("sys", f, intra, on, pid, en, st, E.vol_target(f, tv)).pnl
    lev = E.vol_target(f, 0.25)
    on, pid, en, st = S.overnight_long(f, cond="h1up")
    series["夜間のみ(目標ボラ25%)"] = E.run("on", f, intra, on, pid, en, st, lev).pnl
    on, pid, en, st = S.buy_hold(f)
    series["買い持ち(目標ボラ25%)"] = E.run("bh", f, intra, on, pid, en, st, lev).pnl
    series["買い持ち(全額)"] = E.run("bh1", f, intra, on, pid, en, st, None).pnl

    rows = []
    for name, p in series.items():
        for lab, (a, b) in PERIODS.items():
            m = E.metrics(p.loc[a:b])
            rows.append(dict(戦略=name, 期間=lab, 合計=f"{m['total']:+.0%}", シャープ=f"{m['sharpe']:.2f}",
                             最大DD=f"{m['maxdd']:.0%}"))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    plot({k: series[k] for k in ["推奨候補(目標ボラ25%)", "夜間のみ(目標ボラ25%)", "買い持ち(目標ボラ25%)"]})
    return table


def plot(series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ["/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"]:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    colors = ["#257de0", "#f47230", "#00b894"]
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    start = PERIODS["IS(2025/3-12)"][0]
    for (name, p), c in zip(series.items(), colors):
        eq = (1 + p.loc[start:]).cumprod()
        ax.plot(eq.index, eq.values, color=c, lw=2, label=name)
        ax.annotate(f"{name}  {eq.iloc[-1]:.2f}倍", (eq.index[-1], eq.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=ink)
    oos = pd.Timestamp(PERIODS["OOS(2026/1-11)"][0])
    ax.axvline(oos, color=ink2, lw=1, ls=(0, (4, 3)))
    ax.text(oos, ax.get_ylim()[1], " ← 設定を決めた期間 | 検証期間 →", ha="center", va="bottom", fontsize=8.5, color=ink2)
    ax.axhline(1, color=ink2, lw=0.8)
    ax.set_ylabel("資産（開始時=1）", color=ink2, fontsize=9)
    ax.set_title("キオクシア売買戦略の資産推移（コスト込み・2025/3〜2026/11）", loc="left", fontsize=11, color=ink, pad=18)
    ax.grid(axis="y", color=grid, lw=0.6)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=8.5, length=0)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=ink)
    ax.set_xlim(right=ax.get_xlim()[1] + 110)
    ax.set_xticks(pd.date_range("2025-04-01", "2026-10-01", freq="3MS"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y/%m"))
    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "kioxia_equity.png")


if __name__ == "__main__":
    main()
