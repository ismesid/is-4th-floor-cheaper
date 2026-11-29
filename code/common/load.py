# 依據 plan/preprocessing/PRE02_樣本切分與分析總則/v3.md(tag: PRE02-v3-locked)第 6 節
"""共用讀檔函數。所有分析程式都要透過這裡讀取探索或確認樣本。

用法:
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "common"))
    from load import load_sample, provenance

    df = load_sample("explore")          # 探索樣本(EX03 等只能用這個)
    df = load_sample("confirm")          # 確認樣本(只限已鎖定計畫，見 PRE02 第 6 節)
    lines = provenance(plan="plan/.../v2.md", script="code/.../xxx.py", df=df)

規則:
- 探索用程式不得讀取 clean.csv 或 confirm.csv。
- 確認樣本只能在 IN01–IN04、EX01、EX02 全部鎖定或撤回之後，由計畫負責人執行。
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FILES = {"explore": PROC / "explore.csv", "confirm": PROC / "confirm.csv"}

BOOL_COLS = ["f1", "f2", "f4", "top", "has_mgmt", "has_park", "has_roof_ext", "has_mezz",
             "has_other_ext", "has_ext", "has_furnish", "x1", "x2", "x3", "x4", "x5", "x6",
             "main", "cov_complete"]
STR_COLS = ["編號", "src_season", "city", "district", "quarter", "trade_date", "building_id",
            "btype", "bgroup", "relpos_grp", "split", "split_reason"]


def load_sample(sample: str, main_only: bool = False) -> pd.DataFrame:
    """讀取探索或確認樣本。main_only=True 時只保留主要分析樣本(PRE01 的 main)。"""
    if sample not in FILES:
        raise ValueError(f"sample 必須是 {list(FILES)},收到 {sample!r}")
    df = pd.read_csv(FILES[sample], dtype={c: str for c in STR_COLS}, keep_default_na=False,
                     na_values=[""], encoding="utf-8")
    for c in STR_COLS:
        if c in df:
            df[c] = df[c].fillna("")
    for c in BOOL_COLS:
        df[c] = df[c].map({"True": True, "False": False, True: True, False: False}).astype("boolean")
    df["age_neg"] = df["age_neg"].map({"True": True, "False": False, True: True, False: False}).astype("boolean")
    for c in ["elevator", "rooms", "floor", "total_floors"]:
        df[c] = pd.to_numeric(df[c]).astype("Int64")
    assert (df["split"] == sample).all(), f"{FILES[sample].name} 含有非 {sample} 的列"
    if main_only:
        df = df[df["main"]].copy()
    df.attrs["sample"] = sample
    return df


def provenance(plan: str, script: str, df: pd.DataFrame) -> list[str]:
    """產生出處標註(計畫與版本、程式、執行時間、樣本與筆數)。"""
    name = {"explore": "探索樣本", "confirm": "確認樣本"}.get(df.attrs.get("sample", ""), "未知樣本")
    return [
        f"計畫:{plan}",
        f"程式:{script}",
        f"執行時間:{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"樣本:{name} {len(df)} 筆",
    ]
