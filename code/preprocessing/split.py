# 依據 plan/preprocessing/PRE02_樣本切分與分析總則/v3.md(tag: PRE02-v3-locked)
"""PRE02 探索 / 確認樣本切分。

用法(在專案根目錄執行，需先跑 code/preprocessing/clean.py):
    python code/preprocessing/split.py

輸入:data/processed/clean.csv、data/raw/115S2/a_lvr_land_a.csv(預試資料)
輸出:
    data/processed/split.csv      building_id → split、split_reason
    data/processed/explore.csv    探索樣本
    data/processed/confirm.csv    確認樣本
    analysis/preprocessing/PRE02/切分筆數.md   兩邊的筆數與建物數(不含價格)

切分規則(第 3 節):
    1. 預試建物：115S2 臺北市原始檔全部列的 building_id → explore(pretest)
    2. 其餘建物:sha256("20261120|" + building_id) 前 8 碼 / 16^8 < 0.10 → explore(random)
    3. 其他 → confirm
    若 data/processed/ 已有先前的切分，已出現過的 building_id 與交易(編號)維持原樣本。
本程式不讀取、不計算任何價格。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import building_id  # noqa: E402  與 PRE01 使用同一個函數

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
CLEAN = PROC / "clean.csv"
PRETEST = ROOT / "data" / "raw" / "115S2" / "a_lvr_land_a.csv"
OUT_SPLIT = PROC / "split.csv"
OUT_EXPLORE = PROC / "explore.csv"
OUT_CONFIRM = PROC / "confirm.csv"
OUT_DIR = ROOT / "analysis" / "preprocessing" / "PRE02"
PLAN = "plan/preprocessing/PRE02_樣本切分與分析總則/v3.md(tag PRE02-v3-locked)"
SCRIPT = "code/preprocessing/split.py"

SEED = 20261120
RANDOM_SHARE = 0.10
CSV_KW = dict(index=False, encoding="utf-8", lineterminator="\n", float_format="%.10g", na_rep="")


def hash_u(bid: str) -> float:
    """與清單順序無關的穩定指派值，範圍 [0, 1)。"""
    return int(hashlib.sha256(f"{SEED}|{bid}".encode("utf-8")).hexdigest()[:8], 16) / 16**8


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def md_table(t: pd.DataFrame, index: bool = True) -> str:
    t = t.reset_index() if index else t
    head = "| " + " | ".join(map(str, t.columns)) + " |"
    sep = "|" + "---|" * len(t.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def main() -> None:
    run_time = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean = pd.read_csv(CLEAN, dtype=str, keep_default_na=False, encoding="utf-8")
    cols = list(clean.columns)

    # 1. 預試建物集合 P(115S2 臺北市原始檔全部列，不套用任何篩選)
    pre = pd.read_csv(PRETEST, skiprows=[1], dtype=str, encoding="utf-8-sig", keep_default_na=False)
    P = {building_id("A", a)[0] for a in pre["土地位置建物門牌"]}

    # 2. 先前的切分(PRE01 改版時沿用)
    old_bid: dict[str, tuple[str, str]] = {}
    old_txn: dict[str, tuple[str, str]] = {}
    if OUT_SPLIT.exists():
        s = pd.read_csv(OUT_SPLIT, dtype=str, keep_default_na=False)
        old_bid = {b: (sp, r) for b, sp, r in zip(s["building_id"], s["split"], s["split_reason"])}
    for f in (OUT_EXPLORE, OUT_CONFIRM):
        if f.exists():
            t = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=["編號", "split", "split_reason"])
            old_txn.update({k: (sp, r) for k, sp, r in zip(t["編號"], t["split"], t["split_reason"])})

    # 3. 建物層級指派
    def assign(b: str) -> tuple[str, str]:
        if b in old_bid:
            return old_bid[b]
        if b in P:
            return ("explore", "pretest")
        if hash_u(b) < RANDOM_SHARE:
            return ("explore", "random")
        return ("confirm", "confirm")

    bids = sorted(clean["building_id"].unique())
    amap = {b: assign(b) for b in bids}
    split_df = pd.DataFrame({"building_id": bids,
                             "split": [amap[b][0] for b in bids],
                             "split_reason": [amap[b][1] for b in bids]})

    # 4. 交易層級：已出現過的編號維持原樣本
    clean["split"] = clean["building_id"].map(lambda b: amap[b][0])
    clean["split_reason"] = clean["building_id"].map(lambda b: amap[b][1])
    n_kept_txn = 0
    if old_txn:
        keep = clean["編號"].map(old_txn)
        has = keep.notna()
        n_kept_txn = int((has & (keep.str[0] != clean["split"])).sum())
        clean.loc[has, "split"] = keep[has].str[0]
        clean.loc[has, "split_reason"] = keep[has].str[1]
    n_cross = int((clean.groupby("building_id")["split"].nunique() > 1).sum())

    # 5. 輸出
    if old_bid:  # 保留先前出現過、這次沒出現的 building_id,避免日後被重新指派
        gone = sorted(set(old_bid) - set(bids))
        if gone:
            split_df = pd.concat([split_df, pd.DataFrame({"building_id": gone,
                                                          "split": [old_bid[b][0] for b in gone],
                                                          "split_reason": [old_bid[b][1] for b in gone]})])
            split_df = split_df.sort_values("building_id", kind="mergesort")
    split_df.to_csv(OUT_SPLIT, **CSV_KW)
    clean = clean.sort_values("編號", kind="mergesort")
    out_cols = cols + ["split", "split_reason"]
    clean.loc[clean["split"] == "explore", out_cols].to_csv(OUT_EXPLORE, **CSV_KW)
    clean.loc[clean["split"] == "confirm", out_cols].to_csv(OUT_CONFIRM, **CSV_KW)
    sha = {f.name: sha256(f) for f in (OUT_SPLIT, OUT_EXPLORE, OUT_CONFIRM)}

    # 6. 切分筆數.md(只有筆數)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ex = clean[clean["split"] == "explore"]
    cf = clean[clean["split"] == "confirm"]
    header = [
        f"計畫:{PLAN}",
        f"程式:{SCRIPT}",
        f"執行時間:{run_time}",
        f"樣本：全部資料(clean.csv {len(clean)} 筆)切分為探索 {len(ex)} 筆、確認 {len(cf)} 筆",
    ]

    def summary(d: pd.DataFrame) -> tuple[int, int, int, int]:
        m = d[d["main"] == "True"]
        return len(d), d["building_id"].nunique(), len(m), m["building_id"].nunique()

    md = ["# PRE02 切分筆數", ""] + [f"- {h}" for h in header] + [""]
    md += ["## 兩邊總數", "",
           "| 樣本 | 筆數(clean.csv 全部列) | 建物數 | 筆數(main) | 建物數(main) |", "|---|---|---|---|---|"]
    for name, d in [("探索", ex), ("確認", cf), ("合計", clean)]:
        md.append(f"| {name} | " + " | ".join(f"{v:,}" for v in summary(d)) + " |")
    pt = clean[clean["split_reason"] == "pretest"]
    rd = clean[clean["split_reason"] == "random"]
    md += ["",
           f"- 預試集合 P(115S2 臺北市原始檔全部列):{len(pre):,} 列、{len(P):,} 個 building_id",
           f"- 探索樣本中屬於預試建物:{len(pt):,} 筆、{pt['building_id'].nunique():,} 棟",
           f"- 探索樣本中屬於隨機抽中:{len(rd):,} 筆、{rd['building_id'].nunique():,} 棟",
           f"- 整體探索比例(clean.csv 全部列):{len(ex) / len(clean):.1%}",
           ""]

    md += ["## 各縣市探索比例(clean.csv 全部列)", "", "| 縣市 | 探索筆數 | 確認筆數 | 探索比例 |", "|---|---|---|---|"]
    for c in ["A", "F"]:
        a, b = (ex["city"] == c).sum(), (cf["city"] == c).sum()
        md.append(f"| {c} | {a:,} | {b:,} | {a / (a + b):.1%} |")
    md.append("")

    main_df = clean[clean["main"] == "True"].copy()
    fl = pd.to_numeric(main_df["floor"])
    main_df["樓層"] = np.where(fl >= 6, "6+", fl.astype(int).astype(str))
    g = (main_df.groupby(["city", "bgroup", "樓層", "split"])
         .agg(筆數=("編號", "size"), 建物數=("building_id", "nunique"))
         .unstack("split", fill_value=0))
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    order = [c for c in ["筆數_explore", "建物數_explore", "筆數_confirm", "建物數_confirm"] if c in g.columns]
    md += ["## 縣市 × 建物分組 × 樓層(主要分析樣本 main,只有筆數)", "", md_table(g[order]), ""]

    md += ["## 可重現性與改版紀錄", "",
           f"- 因 PRE01 改版而分在兩邊的 building_id 數:{n_cross}(沒有改版時應為 0)",
           f"- 沿用先前切分而和新指派不同的交易筆數:{n_kept_txn}",
           f"- 先前已有切分檔:{'是' if old_bid else '否(首次切分)'}",
           ""]
    for k, v in sha.items():
        md.append(f"- `{k}` SHA-256:`{v}`")
    md += ["", "格式:UTF-8(無 BOM)、換行 `\\n`、`index=False`、浮點數 `%.10g`、缺漏為空字串;"
               "`split.csv` 依 building_id 排序,`explore.csv`、`confirm.csv` 依編號排序。", ""]
    (OUT_DIR / "切分筆數.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    print(f"完成：探索 {len(ex)} 筆、確認 {len(cf)} 筆;split.csv SHA-256 {sha['split.csv']}")


if __name__ == "__main__":
    sys.exit(main())
