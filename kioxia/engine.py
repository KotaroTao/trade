"""日次P&Lベースのバックテストエンジン。

各戦略は「区間ごとのポジション」を返す:
  pos_on : 前日引け→当日寄付き（持ち越し）のポジション（+1買い / -1売り / 0）
  pos_id : 当日の日中ポジション（entry='open' なら寄付き→引け、'h1' なら10時→引け）
P&L は資金に対する比率（建玉 = 資金 × lev）。lev は前日までの情報で決める（ボラティリティ調整）。

コスト（初期値）
  ・売買1回（片道）0.05% のスリッページ（SBI 日計り信用は手数料・金利0円の前提）
  ・持ち越しは1晩あたり 3%/245（信用の金利・貸株料を保守的に年3%と仮定）
  ・日中の損切り：1時間足の安値/高値が損切り水準に触れたらその水準で決済（寄りで飛んでいれば始値）
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

SLIP = 0.0005
CARRY = 0.03 / 245


@dataclass
class Result:
    name: str
    pnl: pd.Series          # 日次P&L（資金比）
    trades: int
    exposure: float


def intraday_returns(f: pd.DataFrame, intra: pd.DataFrame, pos: pd.Series, entry: str = "open",
                     stop: float | None = None) -> pd.Series:
    """日中ポジションの1単位あたりリターン（損切り考慮、コスト抜き）。"""
    out = pd.Series(0.0, index=f.index)
    stopped = pd.Series(False, index=f.index)
    groups = dict(tuple(intra.groupby("date")))
    for d, p in pos.items():
        if p == 0 or pd.isna(p):
            continue
        if entry == "open":
            px = f.at[d, "open"]
            bars = groups.get(d)
        else:  # 10時の足の始値≒9時台の終値でエントリー
            px = f.at[d, "h1_close"]
            bars = groups.get(d)
            bars = bars[bars.index.hour >= 10] if bars is not None else None
        if pd.isna(px):
            continue
        exit_px = f.at[d, "close"]
        hit = False
        if stop is not None and bars is not None:
            lvl = px * (1 - stop) if p > 0 else px * (1 + stop)
            for i, (_, b) in enumerate(bars.iterrows()):
                o = b["Open"] if not (entry == "open" and i == 0) else px
                if p > 0 and o <= lvl:
                    exit_px = o; hit = True; break
                if p < 0 and o >= lvl:
                    exit_px = o; hit = True; break
                if p > 0 and b["Low"] <= lvl:
                    exit_px = lvl; hit = True; break
                if p < 0 and b["High"] >= lvl:
                    exit_px = lvl; hit = True; break
        out[d] = np.sign(p) * (exit_px / px - 1)
        stopped[d] = hit
    return out, stopped


def run(name: str, f: pd.DataFrame, intra: pd.DataFrame, pos_on=None, pos_id=None, entry="open",
        stop=None, lev=None) -> Result:
    idx = f.index
    pos_on = (pos_on if pos_on is not None else pd.Series(0.0, index=idx)).reindex(idx).fillna(0)
    pos_id = (pos_id if pos_id is not None else pd.Series(0.0, index=idx)).reindex(idx).fillna(0)
    lev = (lev if lev is not None else pd.Series(1.0, index=idx)).reindex(idx).fillna(0)
    gap = f["open"] / f["prev_close"] - 1
    r_on = pos_on * gap - pos_on.abs() * CARRY
    if entry == "h1":  # 持ち越し分は10時まで保有
        r_on = pos_on * (f["h1_close"] / f["prev_close"] - 1).fillna(gap) - pos_on.abs() * CARRY
    r_id, stopped = intraday_returns(f, intra, pos_id, entry, stop)
    # 区間の切り替わりごとに片道コスト
    # 時系列：[持ち越し pos_on(d)] → 寄付き(or 10時) → [日中 pos_id(d)] → 引け → [持ち越し pos_on(d+1)]
    # 損切りした日は引け時点のポジションが0
    held_close = pos_id.where(~stopped, 0.0)
    prev_close_pos = held_close.shift().fillna(0)
    c_open = (pos_id - pos_on).abs()                 # 寄付き（entry="h1" なら10時）での切り替え
    c_stop = pos_id.abs().where(stopped, 0.0)        # 損切りの決済
    c_close = (pos_on - prev_close_pos).abs()        # 前日引けでの切り替え（当日の持ち越し分）
    chg_total = c_open + c_stop + c_close
    cost = chg_total * SLIP
    pnl = lev * (r_on + r_id - cost)
    trades = int(((c_open > 0).sum() + (c_stop > 0).sum() + (c_close > 0).sum()))
    exposure = float(((pos_on != 0) | (pos_id != 0)).mean())
    return Result(name, pnl, trades, exposure)


def metrics(pnl: pd.Series) -> dict:
    r = pnl.dropna()
    if len(r) == 0 or r.std() == 0:
        return dict(total=0.0, cagr=0.0, sharpe=0.0, maxdd=0.0, calmar=0.0, n=len(r))
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    years = len(r) / 245
    cagr = eq.iloc[-1] ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1
    return dict(total=eq.iloc[-1] - 1, cagr=cagr, sharpe=r.mean() / r.std() * np.sqrt(245), maxdd=dd,
                calmar=cagr / -dd if dd < 0 else np.inf, n=len(r))


def vol_target(f: pd.DataFrame, target_ann: float = 0.25, cap: float = 1.0) -> pd.Series:
    """前日までの20日ボラティリティから建玉比率を決める（例：年率25%目標、最大1倍）。"""
    vol_ann = f["k_vol20"] * np.sqrt(245)
    return (target_ann / vol_ann).clip(upper=cap)
