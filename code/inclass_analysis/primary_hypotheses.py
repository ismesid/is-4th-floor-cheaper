# 依據 plan/inclass_analysis/IN03_複迴歸_控制條件/v6.md(tag: IN03-v6-locked)第 6、7 節
# 與 plan/inclass_analysis/IN02_雙因子ANOVA_忌諱與電梯/v7.md(tag: IN02-v7-locked)第 6、7 節
"""主要假設 H-P1、H-P2 的合併處理：Holm、5 類分類、敏感度、固定敘述、對照表、兩者並存。

執行順序:IN01 → IN02 → IN03 → 本程式 → IN04 → 本程式(補 IN04 S3 附加句)。
用法:python code/inclass_analysis/primary_hypotheses.py [--sample confirm|explore] [--indir analysis/inclass_analysis] [--outdir ...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
from report import CLASS_LABEL, ci, classify, holm, md_table, pct, tost_p, two_sided_p  # noqa: E402
from statements import D_E7, coexist, hp_table, with_ci  # noqa: E402

PLANS = ["plan/inclass_analysis/IN02_雙因子ANOVA_忌諱與電梯/v7.md(tag IN02-v7-locked)",
         "plan/inclass_analysis/IN03_複迴歸_控制條件/v6.md(tag IN03-v6-locked)"]
SCRIPT = "code/inclass_analysis/primary_hypotheses.py"
SAMPLE_NAME = {"explore": "探索樣本", "confirm": "確認樣本"}


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, comment="#")


def read_class(md: Path, sample: str, key: str) -> str | None:
    """從結果檔讀分類；檔案不存在或樣本不同 → None。assert 剛好找到一個。"""
    if not md.exists():
        return None
    s = md.read_text(encoding="utf-8")
    if f"樣本:{SAMPLE_NAME[sample]}" not in s:
        return None
    found = re.findall(key, s)
    assert len(found) == 1, f"{md} 中找到 {len(found)} 個分類"
    return found[0]


def main(sample: str, indir: Path, outdir: Path) -> None:
    h1 = read_csv(indir / "IN02" / "hp1.csv").iloc[0]
    h2 = read_csv(indir / "IN03" / "hp2.csv").iloc[0]
    did = read_csv(indir / "IN02" / "did34.csv").iloc[0]
    assert h1["sample"] == h2["sample"] == did["sample"] == sample, "hp1/hp2/did34 的樣本不一致"

    rows = []
    est = [float(h1.estimate), float(h2.estimate)]
    se = [float(h1.se), float(h2.se)]
    p2 = [two_sided_p(e, s) for e, s in zip(est, se)]
    p2h = holm(p2)
    sens = {}
    for sesoi in (0.01, 0.02, 0.03):
        lo, hi = math.log(1 - sesoi), math.log(1 + sesoi)
        pt = [tost_p(e, s, lo, hi) for e, s in zip(est, se)]
        pth = holm(pt)
        sens[sesoi] = [classify(e, a, b, lo, hi) for e, a, b in zip(est, p2h, pth)]
        if sesoi == 0.02:
            pt2, pt2h = pt, pth
    cls = sens[0.02]
    for i, name in enumerate(["H-P1(IN02 D_E7)", "H-P2(IN03 M5 f4)"]):
        lo95, hi95 = ci(est[i], se[i]); lo90, hi90 = ci(est[i], se[i], 0.90)
        rows.append({"假設": name, "點估計": f"{pct(est[i]):.2f}%",
                     "95% CI": f"{pct(lo95):.2f}% ~ {pct(hi95):.2f}%", "90% CI": f"{pct(lo90):.2f}% ~ {pct(hi90):.2f}%",
                     "雙尾 p": p2[i], "Holm 後": p2h[i], "TOST p": pt2[i], "TOST Holm 後": pt2h[i],
                     "分類": f"{cls[i]} {CLASS_LABEL[cls[i]]}",
                     "CI 附加判斷": ("95% CI 上界 < −2%" if hi95 < math.log(0.98) else "95% CI 上界未 < −2%") if cls[i] == "②"
                     else (("95% CI 下界 > +2%" if lo95 > math.log(1.02) else "95% CI 下界未 > +2%") if cls[i] == "③" else ""),
                     "筆數": int([h1, h2][i].n), "建物數": int([h1, h2][i].n_buildings)})
    lo1, hi1 = ci(est[0], se[0])
    de7_text = with_ci(D_E7, cls[0], lo1, hi1)
    q1 = read_class(indir / "IN01" / "結果.md", sample, r"\*\*分類:(①|②|③|④a|④b|⑤) ")
    s3 = read_class(indir / "IN04" / "結果.md", sample, r"S3 分類:(①|②|③|④a|④b|⑤|無法估計)")
    table_text = hp_table(cls[0], cls[1], s3, q1)
    co_text = coexist(cls[0], float(did.estimate), float(did.p_holm))

    outdir.mkdir(parents=True, exist_ok=True)
    prov = [f"計畫:{PLANS[0]};{PLANS[1]}", f"程式:{SCRIPT}",
            f"執行時間:{dt.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"樣本:{SAMPLE_NAME[sample]}(H-P1 {int(h1.n)} 筆、H-P2 {int(h2.n)} 筆)"]
    md = ["# 主要假設 H-P1、H-P2 — 合併結果", ""] + [f"- {x}" for x in prov] + [""]
    md += ["## Holm(雙尾 m = 2、TOST m = 2)與 5 類分類", "", md_table(pd.DataFrame(rows)), ""]
    md += ["## 固定敘述", "",
           f"- **H-P1(D_E7)**:「{de7_text}」",
           f"- **H-P1 與 H-P2 對照**:「{table_text}」",
           f"- **忌諱與電梯是否並存**(H-P1 + IN02 DiD₃₄):「{co_text}」",
           f"- IN01 Q1 分類:{q1 or '待 IN01 Q1'};IN04 S3 分類:{s3 or '待 IN04 S3'}", ""]
    md += ["## 敏感度呈現(只做呈現，結論一律以 ±2% 為準)", "",
           md_table(pd.DataFrame([{"SESOI": f"±{int(k * 100)}%", "H-P1": v[0], "H-P2": v[1]} for k, v in sens.items()])), ""]
    (outdir / "主要假設.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"主要假設合併完成({sample});H-P1 {cls[0]}、H-P2 {cls[1]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--indir", default=str(ROOT / "analysis" / "inclass_analysis"))
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "inclass_analysis" / "IN03"))
    a = ap.parse_args()
    main(a.sample, Path(a.indir), Path(a.outdir))
