# 依據 plan/preprocessing/PRE02_樣本切分與分析總則/v3.md(tag: PRE02-v3-locked)第 7 節
"""共用的判讀工具：叢集穩健估計的 % 換算、TOST、Holm、5 類分類表、Markdown 表格。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SESOI = 0.02
L = math.log(1 - SESOI)   # ln(0.98)
U = math.log(1 + SESOI)   # ln(1.02)


def pct(x: float) -> float:
    """log 尺度換算成 %:(e^x − 1) × 100。"""
    return (math.exp(x) - 1) * 100


def two_sided_p(est: float, se: float) -> float:
    return float(2 * stats.norm.sf(abs(est / se)))


def tost_p(est: float, se: float, lo: float = L, hi: float = U) -> float:
    """TOST:H0 β ≤ lo 與 H0 β ≥ hi 兩個單尾檢定(常態)，取較大的 p。"""
    p_lo = stats.norm.sf((est - lo) / se)
    p_hi = stats.norm.cdf((est - hi) / se)
    return float(max(p_lo, p_hi))


def ci(est: float, se: float, level: float = 0.95) -> tuple[float, float]:
    z = stats.norm.ppf(1 - (1 - level) / 2)
    return est - z * se, est + z * se


def holm(pvals: list[float]) -> list[float]:
    """Holm 校正(statsmodels multipletests)。空清單回傳空清單。"""
    if len(pvals) == 0:
        return []
    return list(multipletests(pvals, alpha=0.05, method="holm")[1])


def classify(est: float, p_holm: float, tost_holm: float, lo: float = L, hi: float = U) -> str:
    """PRE02 v3 的 5 類分類表(由上往下判斷);④ 依點估計正負號分 ④a、④b。"""
    if tost_holm < 0.05:
        return "①"
    if p_holm < 0.05 and est <= lo:
        return "②"
    if p_holm < 0.05 and est >= hi:
        return "③"
    if p_holm < 0.05:
        return "④a" if est < 0 else "④b"
    return "⑤"


CLASS_LABEL = {
    "①": "沒有實務上有意義的效果(在 ±2% 內)",
    "②": "顯著折價，點估計達實務門檻",
    "③": "顯著溢價，點估計達實務門檻",
    "④a": "統計上顯著，但點估計小於實務門檻(負)",
    "④b": "統計上顯著，但點估計小於實務門檻(正)",
    "⑤": "無法確定",
}


def md_table(t: pd.DataFrame, index: bool = False, floatfmt: str = "{:.4g}") -> str:
    t = t.reset_index() if index else t

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def to_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """nullable boolean / Int64 轉成 numpy 的 int / float,避免 patsy 出錯。"""
    out = df.copy()
    for c in cols:
        if c not in out:
            continue
        s = out[c]
        if str(s.dtype) == "boolean":
            out[c] = s.astype("float").astype("Int64").astype(int) if s.notna().all() else s.astype("float")
        elif str(s.dtype) == "Int64":
            out[c] = s.astype(int) if s.notna().all() else s.astype("float")
    return out
