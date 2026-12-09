# 依據 plan/extra_analysis/EX06_估價器網站/v4.md(tag: EX06-v4-locked)第 6.8 節
"""EX06 v4:各行政區的典型房子(只讀共變數，不讀價格)，以及一致性檢查用的迴歸對照。

用法:python code/extra_analysis/ex06_reference.py [--sample confirm|explore]

產出:
    docs/estimator/reference.json                  網站用，各區典型房子(由本程式產生，不手動修改)
    analysis/extra_analysis/EX06/典型房子.md        37 區的典型房子與組合筆數(不含價格)
    data/processed/EX06/contrib_check.csv          一致性檢查第 4 項：Python 獨立計算的迴歸各組影響(不上 GitHub)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
sys.path.insert(0, str(ROOT / "code" / "extra_analysis"))
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_NUMERIC, numeric_design, prepare  # noqa: E402
from report import md_table  # noqa: E402

PLAN = "plan/extra_analysis/EX06_估價器網站/v4.md(tag EX06-v4-locked)"
SCRIPT = "code/extra_analysis/ex06_reference.py"
HEADER = "**應用(事後):不檢定任何研究假設，結果不改變任何已鎖定計畫的結論**"
# 3 節的樣本：EX01 的 NEED 欄位不可缺漏(只用來篩列；本程式不讀價格的數值)
NEED = ["log_price", "price_ping", "f4", "age", "district", "floor", "total_floors", "top", "f1", "f2", "elevator",
        "tower", "area_ping", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext",
        "has_furnish", "quarter", "relpos", "building_id"]
BTYPE_ORDER = ["公寓", "華廈", "住宅大樓"]
FLAGS = ["elevator", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish"]
GROUPS = [   # 6.8 因素分組(顯示順序)
    ("建物型態與電梯", ["btype", "elevator"]),
    ("樓層位置", ["floor", "total_floors"]),
    ("屋齡", ["age"]),
    ("大小", ["area_ping", "rooms"]),
    ("管理組織", ["has_mgmt"]),
    ("車位", ["has_park"]),
    ("增建與夾層", ["has_roof_ext", "has_mezz", "has_other_ext"]),
    ("裝潢", ["has_furnish"]),
]
RAW = ["district", "btype", "elevator", "floor", "total_floors", "age", "area_ping", "rooms", "has_mgmt",
       "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish"]
COMBO_MIN = 30
N_CHECK = 1000


def half_up(x: float) -> int:
    """.5 進位(不用 Python 的 round(),它是銀行家捨入)。"""
    return int(math.floor(x + 0.5))


def typical(df: pd.DataFrame, combos: pd.Series) -> pd.DataFrame:
    rows = []
    for d, sub in df.groupby("district", sort=True):
        cnt = sub["btype"].value_counts()
        bt = max(BTYPE_ORDER, key=lambda b: (cnt.get(b, 0), -BTYPE_ORDER.index(b)))
        s2 = sub[sub["btype"] == bt]
        r = {"district": d, "btype": bt, "n_district": len(sub), "n_type": len(s2)}
        r["age"] = float(s2["age"].median())
        r["area_ping"] = float(s2["area_ping"].median())
        r["total_floors"] = half_up(s2["total_floors"].median())
        r["rooms"] = half_up(s2["rooms"].median())
        r["floor"] = min(half_up(s2["floor"].median()), r["total_floors"])
        for c in FLAGS:
            r[c] = int(s2[c].mean() > 0.5)
        key = (bt, r["elevator"], r["total_floors"])
        r["fallback"] = False
        if combos.get(key, 0) < COMBO_MIN:   # 備案：總樓層改成眾數(同數取較小者)
            s3 = s2[s2["elevator"] == r["elevator"]]
            vc = s3["total_floors"].value_counts()
            tf = int(min(vc[vc == vc.max()].index))
            r["total_floors"] = tf
            r["floor"] = min(half_up(s3.loc[s3["total_floors"] == tf, "floor"].median()), tf)
            r["fallback"] = True
        r["combo_n"] = int(combos.get((bt, r["elevator"], r["total_floors"]), 0))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Python 獨立計算的迴歸(一致性檢查第 4 項)
def reg_design(raw: pd.DataFrame, f4_override: pd.Series | None = None) -> pd.DataFrame:
    x = raw.copy()
    for c in ["floor", "total_floors", "rooms"] + FLAGS:
        x[c] = x[c].astype(int)
    x["tower"] = (x["btype"] == "住宅大樓").astype(int)
    x["top"] = (x["floor"] == x["total_floors"]).astype(int)
    x["f1"] = (x["floor"] == 1).astype(int)
    x["f2"] = (x["floor"] == 2).astype(int)
    x["f4"] = (x["floor"] == 4).astype(int) if f4_override is None else f4_override.astype(int)
    x["floor_c"] = x["floor"] - 5
    return x


def reg_price(raw: pd.DataFrame, meta: dict, f4_override=None) -> np.ndarray:
    x = reg_design(raw, f4_override)
    nd = numeric_design(x)
    g = meta["reg"]
    s = g["intercept"] + nd[M5_NUMERIC].values @ np.array([g["numeric"][c] for c in M5_NUMERIC])
    for name, spec in g["cat"].items():
        s = s + x[name].map(lambda v: spec["coef"].get(str(v), 0.0)).values
    return np.exp(s)


def main(sample: str) -> None:
    df = prepare(load_sample(sample, main_only=True))
    df = df[df.cov_complete == 1].dropna(subset=NEED).copy()
    df = df.sort_values(["building_id", "編號"], kind="mergesort").reset_index(drop=True)
    df = df[RAW + ["quarter"]].copy()   # 之後只用共變數
    prov = provenance(PLAN, SCRIPT, df)
    meta = json.loads((ROOT / "docs/estimator/meta.json").read_text(encoding="utf-8"))
    assert len(df) == meta["n"], (len(df), meta["n"])
    combos = df.groupby(["btype", "elevator", "total_floors"]).size()
    ref = typical(df, combos)
    assert len(ref) == len(meta["districts"]) and sorted(ref.district) == sorted(meta["districts"])
    assert (ref["floor"] <= ref["total_floors"]).all() and (ref["floor"] >= 1).all()
    for c, (lo, hi) in meta["ranges"].items():
        assert ref[c].between(lo, hi).all(), c

    # reference.json(網站用)
    out_ref = {
        "plan": PLAN, "script": SCRIPT, "provenance": prov, "quarter": meta["quarter"],
        "combo_min": COMBO_MIN,
        "groups": [{"name": n, "fields": f} for n, f in GROUPS],
        "districts": {},
    }
    for _, r in ref.iterrows():
        v = {c: (str(r[c]) if c in ("btype", "district") else
                 float(r[c]) if c in ("age", "area_ping") else int(r[c])) for c in RAW}
        v.update(n_district=int(r.n_district), n_type=int(r.n_type), combo_n=int(r.combo_n),
                 fallback=bool(r.fallback))
        out_ref["districts"][r.district] = v
    site = ROOT / "docs" / "estimator"
    (site / "reference.json").write_text(json.dumps(out_ref, ensure_ascii=False, indent=1, allow_nan=False),
                                         encoding="utf-8", newline="\n")

    # 典型房子.md(不含價格)
    show = ref.copy()
    show["行政區"] = show["district"].str[2:]
    show["縣市"] = show["district"].str[0].map({"A": "臺北市", "F": "新北市"})
    yn = lambda v: "有" if v else "無"   # noqa: E731
    tab = pd.DataFrame({
        "縣市": show["縣市"], "行政區": show["行政區"], "該區筆數": show.n_district, "型態": show.btype,
        "該型態筆數": show.n_type, "電梯": show.elevator.map(yn), "樓層": show.floor, "總樓層": show.total_floors,
        "屋齡": show.age.round(1), "坪數": show.area_ping.round(2), "房數": show.rooms,
        "管理組織": show.has_mgmt.map(yn), "車位": show.has_park.map(yn),
        "增建夾層": [("頂" if a else "") + ("夾" if b else "") + ("其" if c else "") or "無"
                   for a, b, c in zip(show.has_roof_ext, show.has_mezz, show.has_other_ext)],
        "裝潢": show.has_furnish.map(yn), "組合筆數": show.combo_n, "備案": show.fallback.map({True: "是", False: ""}),
    })
    md = ["# EX06 v4 各行政區的典型房子", "", HEADER, ""] + [f"- {p}" for p in prov] + [
        "- **只用共變數，不讀任何價格欄位**", "",
        "規則(6.8):先取該區筆數最多的建物型態，其他欄位都在「該區、該型態」的列中取中位數(整數欄 .5 進位)或多數(> 50%)。"
        f"(型態、電梯、總樓層)組合在樣本中少於 {COMBO_MIN} 筆時，總樓層改成眾數、樓層改成該總樓層的中位數(備案)。", "",
        md_table(tab), "",
        f"- 使用備案的區:{int(ref.fallback.sum())} 區；備案後組合仍少於 {COMBO_MIN} 筆的區:{int((ref.combo_n < COMBO_MIN).sum())} 區",
        f"- 該區樣本少於 {COMBO_MIN} 筆(網站會提醒典型房子不一定有代表性):"
        f"{'、'.join(show.loc[show.n_district < COMBO_MIN, '行政區']) or '無'}",
        "- 每個典型房子都通過 6.7 的輸入檢查(樓層 ≤ 總樓層、在樣本範圍內)。", ""]
    out = ROOT / "analysis" / "extra_analysis" / "EX06"
    (out / "典型房子.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    # 一致性檢查第 4 項：前 1,000 列(季別 115Q3)的迴歸各組影響，Python 獨立計算
    x = df.head(N_CHECK)[RAW].reset_index(drop=True).copy()
    x["quarter"] = meta["quarter"]
    xr = pd.DataFrame([out_ref["districts"][d] for d in x["district"]])[RAW]
    xr["quarter"] = meta["quarter"]
    p_x = reg_price(x, meta)
    chk = pd.DataFrame({"row": range(len(x)), "reg_x": p_x, "reg_ref": reg_price(xr, meta)})
    for gi, (_, fields) in enumerate(GROUPS):
        y = x.copy()
        for f in fields:
            y[f] = xr[f].values
        chk[f"reg_g{gi}"] = p_x - reg_price(y, meta)
    f4x = (x["floor"].astype(int) == 4).astype(int)
    f4r = (xr["floor"].astype(int) == 4).astype(int)
    lab = p_x - reg_price(x, meta, f4_override=f4r)
    chk["reg_label"] = np.where(f4x != f4r, lab, np.nan)
    work = ROOT / "data" / "processed" / "EX06"
    work.mkdir(parents=True, exist_ok=True)
    chk.to_csv(work / "contrib_check.csv", index=False, encoding="utf-8", lineterminator="\n", float_format="%.17g")
    print(f"EX06 v4 典型房子完成：{len(ref)} 區，備案 {int(ref.fallback.sum())} 區，"
          f"組合 < {COMBO_MIN} 筆 {int((ref.combo_n < COMBO_MIN).sum())} 區")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    main(ap.parse_args().sample)
