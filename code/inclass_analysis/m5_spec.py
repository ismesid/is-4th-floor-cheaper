# 依據 plan/inclass_analysis/IN03_複迴歸_控制條件/v6.md(tag: IN03-v6-locked)第 4、6 節
"""M1–M5 的共用設定：formula、M5 的數值項與類別項清單、係數名稱常數、型態轉換。

IN03、IN04、EX01、EX02 一律從這裡匯入。
formula 中的 `np.log` 需要呼叫端 `import numpy as np`(patsy 從呼叫端的命名空間找)。
"""
from __future__ import annotations

import pandas as pd

F4 = "f4"
F2 = "f2"
ELEV_FLOOR = ["elevator:floor_c", "elevator:I(floor_c ** 2)"]

TERMS = {
    "M1": ["f4"],
    "M2": ["age", "I(age ** 2)"],
    "M3": ["C(district)"],
    "M4a": ["floor_c", "I(floor_c ** 2)", "top", "f1", "f2", "total_floors"],
    "M4b": ["elevator", "tower", "elevator:floor_c", "elevator:I(floor_c ** 2)", "elevator:top"],
    "M5": ["np.log(area_ping)", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz",
           "has_other_ext", "has_furnish", "C(quarter)"],
}
ORDER = ["M1", "M2", "M3", "M4a", "M4b", "M5"]


def terms_upto(model: str) -> list[str]:
    out: list[str] = []
    for m in ORDER:
        out += TERMS[m]
        if m == model:
            return out
    raise ValueError(model)


def formula(model: str, y: str = "log_price", drop: list[str] | None = None, add: list[str] | None = None) -> str:
    t = [x for x in terms_upto(model) if x not in (drop or [])] + list(add or [])
    return f"{y} ~ " + " + ".join(t)


M5_TERMS = terms_upto("M5")
M5_FORMULA = formula("M5")

# EX01 迴歸用：M5 的數值項(展開成欄位)與類別項
M5_NUMERIC = ["f4", "age", "age2", "floor_c", "floor_c2", "top", "f1", "f2", "total_floors",
              "elevator", "tower", "elev_floor_c", "elev_floor_c2", "elev_top",
              "ln_area", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz",
              "has_other_ext", "has_furnish"]
M5_CATEGORICAL = ["district", "quarter"]

BINARY = ["f1", "f2", "f4", "top", "elevator", "tower", "has_mgmt", "has_park", "has_roof_ext",
          "has_mezz", "has_other_ext", "has_furnish", "age_neg", "x1", "x2", "x3", "x4", "x5", "x6",
          "main", "cov_complete"]
INTS = ["floor", "total_floors", "rooms"]
FLOATS = ["log_price", "price_ping", "price_ping_total", "area_ping", "main_area_ping", "age", "age0", "relpos"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """IN03 第 4 節的型態轉換：二元 → int(0/1),整數 → int,連續 → float;新增 floor_c、tower。
    有缺漏的二元 / 整數欄位轉成 float(保留 NaN),由各分析自行排除。"""
    out = df.copy()
    if "btype" in out:
        out["tower"] = (out["btype"] == "住宅大樓").astype(int)
    for c in BINARY + INTS:
        if c not in out:
            continue
        s = out[c]
        if str(s.dtype) == "boolean":
            s = s.astype("float")
        s = pd.to_numeric(s, errors="coerce")
        out[c] = s.astype(int) if s.notna().all() else s.astype(float)
    for c in FLOATS:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out["floor_c"] = out["floor"] - 5
    for c in ["district", "quarter"]:
        if c in out:
            out[c] = out[c].astype(str)
    return out


def numeric_design(df: pd.DataFrame) -> pd.DataFrame:
    """EX01 用：依 M5 展開數值項(和 formula 相同的欄位)。"""
    d = pd.DataFrame(index=df.index)
    d["f4"] = df["f4"]
    d["age"] = df["age"]
    d["age2"] = df["age"] ** 2
    d["floor_c"] = df["floor_c"]
    d["floor_c2"] = df["floor_c"] ** 2
    for c in ["top", "f1", "f2", "total_floors", "elevator", "tower", "rooms", "has_mgmt", "has_park",
              "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish"]:
        d[c] = df[c]
    d["elev_floor_c"] = df["elevator"] * df["floor_c"]
    d["elev_floor_c2"] = df["elevator"] * df["floor_c"] ** 2
    d["elev_top"] = df["elevator"] * df["top"]
    import numpy as np
    d["ln_area"] = np.log(df["area_ping"])
    return d[M5_NUMERIC]
