# 依據 plan/inclass_analysis/IN04_子樣本與敏感度分析/v4.md(tag: IN04-v4-locked)第 6 節「無法估計時的處理」
"""設計矩陣檢查(IN04、EX02 共用)。只看自變數，不看價格。

演算法:
1. 刪除在樣本中 nunique()==1 的變數及包含它的所有 term(f4 沒有變異 → 無法估計)。
2. 用 patsy 建設計矩陣，matrix_rank(預設容許誤差)檢查；滿秩就結束。
3. 秩不足時，若刪掉 f4 欄後秩不變 → 無法估計。
4. 否則依固定順序逐一檢查 term,只刪「刪掉後秩不變」的 term,刪後重算；滿秩就停。
5. 清單用完仍秩不足 → 無法估計。永遠不刪 f4。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import patsy

DROP_ORDER = ["elevator:top", "elevator:I(floor_c ** 2)", "elevator:floor_c", "tower", "total_floors",
              "age_neg", "presale", "has_mezz", "has_furnish", "has_roof_ext", "has_other_ext",
              "has_park", "has_mgmt", "rooms", "I(floor_c ** 2)", "f1", "f2", "top"]
PROTECTED = "f4"


def _vars_in_term(term: str) -> set[str]:
    names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", term))
    return names - {"C", "I", "np", "log", "Treatment"}


def _design(rhs_terms: list[str], data: pd.DataFrame, eval_env):
    f = "1 + " + " + ".join(rhs_terms) if rhs_terms else "1"
    X = patsy.dmatrix(f, data, return_type="dataframe", eval_env=eval_env)
    return X


def _term_columns(X: pd.DataFrame, term: str) -> list[str]:
    di = X.design_info
    for t, sl in di.term_name_slices.items():
        if t == term:
            return list(X.columns[sl])
    return []


def check(rhs_terms: list[str], data: pd.DataFrame, f4_term: str = PROTECTED, eval_env=1) -> dict:
    """回傳 {'terms': 保留的 terms, 'dropped': 刪掉的 terms, 'estimable': bool, 'reason': str}。

    rhs_terms 用 patsy term 名稱(例如 'elevator:top'、'C(district)')。f4_term 是要保護的 term。
    """
    env = patsy.EvalEnvironment.capture(eval_env + 1) if isinstance(eval_env, int) else eval_env
    terms = list(rhs_terms)
    dropped: list[str] = []
    # 1. 無變異的變數
    const_vars = {c for c in data.columns if data[c].nunique(dropna=True) <= 1}
    if f4_term and (_vars_in_term(f4_term) & const_vars):
        return dict(terms=terms, dropped=dropped, estimable=False, reason=f"{f4_term} 沒有變異")
    for t in list(terms):
        if _vars_in_term(t) & const_vars:
            terms.remove(t)
            dropped.append(t)
    # 2. 秩
    X = _design(terms, data, env)
    full = np.linalg.matrix_rank(X.values)
    if full == X.shape[1]:
        return dict(terms=terms, dropped=dropped, estimable=True, reason="")
    # 3. f4 是否在相依關係中
    if f4_term:
        f4cols = _term_columns(X, f4_term)
        rest = X.drop(columns=f4cols)
        if np.linalg.matrix_rank(rest.values) == full:
            return dict(terms=terms, dropped=dropped, estimable=False, reason=f"{f4_term} 在線性相依關係中")
    # 4. 依序只刪多餘的 term
    for t in DROP_ORDER:
        if t not in terms:
            continue
        cols = _term_columns(X, t)
        if not cols:
            continue
        Xr = X.drop(columns=cols)
        if np.linalg.matrix_rank(Xr.values) == full:
            terms.remove(t)
            dropped.append(t)
            X = _design(terms, data, env)
            full = np.linalg.matrix_rank(X.values)
            if full == X.shape[1]:
                return dict(terms=terms, dropped=dropped, estimable=True, reason="")
    return dict(terms=terms, dropped=dropped, estimable=False, reason="刪完清單仍秩不足")


def within_check(rhs_terms: list[str], data: pd.DataFrame, groups, f4_term: str = PROTECTED, eval_env=0, tol: float = 1e-10) -> dict:
    """依據 plan/extra_analysis/EX04_同棟比較/v2.md(tag: EX04-v2-locked)第 6 節。

    組內轉換後的設計矩陣檢查(不修改上面的 check() 與 DROP_ORDER):
    1. patsy 建設計矩陣(含截距)後刪掉截距；2. 每欄減同組平均；
    3. 轉換後全為 0(|值| < tol)的欄刪除(f4 全為 0 → 無法估計);一個 term 的欄全被刪 → 該 term 記為刪除；
    4. 再套 IN04 v4 的演算法(f4 在相依關係中 → 無法估計；否則依 DROP_ORDER 只刪「刪掉後秩不變」的 term)。
    回傳 {'X': 轉換後矩陣, 'dropped': [...], 'estimable': bool, 'reason': str}。
    """
    env = patsy.EvalEnvironment.capture(eval_env + 1) if isinstance(eval_env, int) else eval_env
    X = _design(list(rhs_terms), data, env)
    term_cols = {t: list(X.columns[sl]) for t, sl in X.design_info.term_name_slices.items() if t != "Intercept"}
    X = X.drop(columns=["Intercept"])
    g = pd.Series(np.asarray(groups), index=X.index)
    Xw = X - X.groupby(g.values).transform("mean")
    dropped: list[str] = []
    zero = [c for c in Xw.columns if np.all(np.abs(Xw[c].values) < tol)]
    if f4_term and any(c in zero for c in term_cols.get(f4_term, [])):
        return dict(X=Xw, dropped=dropped, estimable=False, reason=f"{f4_term} 組內轉換後全為 0")
    Xw = Xw.drop(columns=zero)
    for t, cols in term_cols.items():
        term_cols[t] = [c for c in cols if c not in zero]
        if not term_cols[t]:
            dropped.append(t)
    full = np.linalg.matrix_rank(Xw.values)
    if full == Xw.shape[1]:
        return dict(X=Xw, dropped=dropped, estimable=True, reason="")
    if f4_term:
        if np.linalg.matrix_rank(Xw.drop(columns=term_cols[f4_term]).values) == full:
            return dict(X=Xw, dropped=dropped, estimable=False, reason=f"{f4_term} 在線性相依關係中")
    for t in DROP_ORDER:
        cols = term_cols.get(t, [])
        if not cols or t in dropped:
            continue
        if np.linalg.matrix_rank(Xw.drop(columns=cols).values) == full:
            Xw = Xw.drop(columns=cols); dropped.append(t)
            full = np.linalg.matrix_rank(Xw.values)
            if full == Xw.shape[1]:
                return dict(X=Xw, dropped=dropped, estimable=True, reason="")
    return dict(X=Xw, dropped=dropped, estimable=False, reason="刪完清單仍秩不足")
