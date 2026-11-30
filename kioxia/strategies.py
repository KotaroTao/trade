"""戦略の定義。各関数は (pos_on, pos_id, entry, stop) を返す。
すべて「その時点で分かっている情報」だけでポジションを決める。
  pos_on[d] : d-1 の引けで建て、d の寄付き（または10時）まで持ち越すポジション
  pos_id[d] : d の日中ポジション
"""
import numpy as np
import pandas as pd

US_SEMIS = ["us_sox", "us_nvda", "us_mu", "us_sndk", "us_qqq"]


def us_composite(f):
    return f[US_SEMIS].mean(axis=1)


# ---------- デイトレ（日中のみ） ----------
def fade_us(f, thr=0.01, stop=None, entry="open"):
    """前夜の米国半導体株の動きと逆方向に、寄り→引けで取引。"""
    s = us_composite(f)
    pos = pd.Series(np.where(s > thr, -1, np.where(s < -thr, 1, 0)), index=f.index, dtype=float)
    return None, pos, entry, stop


def fade_gap_resid(f, thr=0.02, stop=None, window=120):
    """寄付きギャップのうち、米国株・日経先物で説明できない部分（残差）を逆張り。
    ギャップ ≈ a + b・US合成 + c・日経先物 を過去 window 日で推定（当日は含めない）。"""
    X = pd.DataFrame({"us": us_composite(f), "nk": f["ov_nk_fut"]}).fillna(0)
    y = f["gap"]
    resid = pd.Series(np.nan, index=f.index)
    for i in range(window, len(f)):
        Xi = np.column_stack([np.ones(window), X.iloc[i - window:i].values])
        b = np.linalg.lstsq(Xi, y.iloc[i - window:i].values, rcond=None)[0]
        pred = b[0] + X.iloc[i].values @ b[1:]
        resid.iloc[i] = y.iloc[i] - pred
    pos = pd.Series(np.where(resid > thr, -1, np.where(resid < -thr, 1, 0)), index=f.index, dtype=float)
    return None, pos, "open", stop


def sndk_gap_fade(f, thr=0.03, stop=None):
    """元のルール（SNDK前日騰落率を1:1で当てはめ、寄付きで±thr乖離なら逆張り、寄り→引け）。"""
    dev = (1 + f["gap"]) / (1 + f["us_sndk"]) - 1
    pos = pd.Series(np.where(dev > thr, -1, np.where(dev < -thr, 1, 0)), index=f.index, dtype=float)
    return None, pos, "open", stop


def first_hour(f, thr=0.01, mode="follow", stop=None):
    """9時台の値動き（寄り→10時）に順張り/逆張りし、10時→引け。"""
    s = f["h1_ret"]
    sign = 1 if mode == "follow" else -1
    pos = pd.Series(np.where(s > thr, sign, np.where(s < -thr, -sign, 0)), index=f.index, dtype=float)
    return None, pos, "h1", stop


def ridge_intraday(f, feats, alpha=10.0, thr=0.0, min_train=120, refit=20, target="y_oc", stop=None):
    """リッジ回帰で寄り→引けを予測（ウォークフォワード：過去データだけで学習、20日ごとに再学習）。"""
    X = f[feats].astype(float)
    y = f[target]
    pred = pd.Series(np.nan, index=f.index)
    coef = None
    for i in range(min_train, len(f)):
        if coef is None or (i - min_train) % refit == 0:
            tr = slice(0, i)
            Xt, yt = X.iloc[tr], y.iloc[tr]
            ok = yt.notna()
            Xt, yt = Xt[ok], yt[ok]
            mu, sd = Xt.mean(), Xt.std().replace(0, 1)
            Z = ((Xt - mu) / sd).fillna(0).values
            ym = yt.mean()
            coef = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (yt.values - ym))
            params = (mu, sd, ym)
        mu, sd, ym = params
        z = ((X.iloc[i] - mu) / sd).fillna(0).values
        pred.iloc[i] = ym + z @ coef
    pos = pd.Series(np.where(pred > thr, 1, np.where(pred < -thr, -1, 0)), index=f.index, dtype=float)
    pos[pred.isna()] = 0
    return None, pos, "open", stop


# ---------- 持ち越し・スイング ----------
def overnight_long(f, cond=None):
    """引けで買い、翌日寄付きで売る（夜間だけ保有）。cond: 'strong'=当日の寄り→引けがプラスの日だけ。"""
    on = pd.Series(1.0, index=f.index)
    if cond == "strong":
        on = (f["y_oc"] > 0).astype(float).shift().fillna(0)  # 前日（建てる日）の日中がプラス
    elif cond == "h1up":
        on = (f["h1_ret"] > 0).astype(float).shift().fillna(0)
    return on, None, "open", None


def buy_hold(f):
    one = pd.Series(1.0, index=f.index)
    return one, one, "open", None


def ma_trend(f, fast=5, slow=20, short=False):
    """終値の移動平均クロス。fast>slow で買い（short=True なら逆で売り）。引けで判断・引けで売買。"""
    c = f["close"]
    sig = np.where(c.rolling(fast).mean() > c.rolling(slow).mean(), 1.0, -1.0 if short else 0.0)
    sig = pd.Series(sig, index=f.index)
    sig[c.rolling(slow).mean().isna()] = 0
    on = sig.shift().fillna(0)          # d-1 の引けで決めたポジションを d の夜間・日中に保有
    return on, on, "open", None


def breakout(f, n=20, short=False):
    """n日高値更新で買い、n日安値更新で手仕舞い（short=True なら売り転換）。"""
    c = f["close"]
    hi = c.rolling(n).max().shift()
    lo = c.rolling(n).min().shift()
    pos = []
    p = 0.0
    for d in f.index:
        if c[d] > hi[d]:
            p = 1.0
        elif c[d] < lo[d]:
            p = -1.0 if short else 0.0
        pos.append(p)
    pos = pd.Series(pos, index=f.index)
    on = pos.shift().fillna(0)
    return on, on, "open", None


def combine(*parts):
    """区間ごとに足し合わせる（夜間戦略＋日中戦略など、時間帯が重ならない組み合わせ用）。"""
    on = sum(p[0] for p in parts if p[0] is not None)
    idp = [p[1] for p in parts if p[1] is not None]
    pid = sum(idp) if idp else None
    entries = {p[2] for p in parts if p[1] is not None}
    stops = [p[3] for p in parts if p[3] is not None]
    return on, pid, (entries.pop() if entries else "open"), (stops[0] if stops else None)
