# 依據 plan/inclass_analysis/IN01_t檢定_現象確認/v4.md(tag: IN01-v4-locked)
"""IN01 t 檢定：現象確認(4 樓 vs 其他樓層)。

用法(在專案根目錄):
    python code/inclass_analysis/in01_ttest.py [--sample confirm|explore] [--outdir 路徑]

確認樣本只能在 IN01–IN04、EX01、EX02 全部鎖定或撤回、且 README 的開跑條件成立後執行(PRE02 v3 第 6 節)。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
from load import load_sample, provenance  # noqa: E402
from report import (CLASS_LABEL, L, U, ci, classify, holm, md_table, pct,  # noqa: E402
                    to_numeric_frame, tost_p, two_sided_p)

PLAN = "plan/inclass_analysis/IN01_t檢定_現象確認/v4.md(tag IN01-v4-locked)"
SCRIPT = "code/inclass_analysis/in01_ttest.py"
EXPECTED_N_CONFIRM = 59686

Q1_TEXT = {
    "①": "4 樓和其他樓層的平均單價差異在 ±2% 內，沒有實務上有意義的差異；『4 樓便宜』在不控制任何條件時不成立。",
    "②": "4 樓的平均單價顯著較低，點估計的差距達到 2% 的實務門檻；『4 樓便宜』的現象存在。",
    "③": "4 樓的平均單價顯著較高，和『4 樓便宜』的說法相反。",
    "④a": "4 樓的平均單價在統計上可偵測到較低，但幅度小於 2% 的實務門檻；『4 樓便宜』只在很小的幅度上成立。",
    "④b": "4 樓的平均單價在統計上可偵測到較高，但幅度小於 2% 的實務門檻；沒有『4 樓便宜』的現象。",
    "⑤": "資料不足以判斷 4 樓是否比較便宜。",
}
Q1B_NAME = {"age": "屋齡", "elevator": "有電梯比例", "top": "頂樓比例"}


def cluster_ols(formula: str, df: pd.DataFrame):
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["_g"]})


def main(sample: str, outdir: Path) -> None:
    df = load_sample(sample, main_only=True)
    if sample == "confirm":
        assert len(df) == EXPECTED_N_CONFIRM, f"確認樣本筆數 {len(df)} ≠ {EXPECTED_N_CONFIRM}"
    df = to_numeric_frame(df, ["f4", "elevator", "top", "floor", "total_floors"])
    df = df[df["log_price"].notna()].copy()
    df["_g"] = pd.factorize(df["building_id"])[0]
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- Q1 判定用
    m = cluster_ols("log_price ~ f4", df)
    b, se = float(m.params["f4"]), float(m.bse["f4"])
    p2, pt = two_sided_p(b, se), tost_p(b, se)
    lo95, hi95 = ci(b, se, 0.95)
    lo90, hi90 = ci(b, se, 0.90)

    # ---------------- Q1 課堂呈現：Welch t
    g4, g0 = df.loc[df["f4"] == 1, "log_price"], df.loc[df["f4"] == 0, "log_price"]
    welch = stats.ttest_ind(g4, g0, equal_var=False)
    v4, v0 = g4.var(ddof=1) / len(g4), g0.var(ddof=1) / len(g0)
    welch_df = (v4 + v0) ** 2 / (v4 ** 2 / (len(g4) - 1) + v0 ** 2 / (len(g0) - 1))

    # ---------------- Q1b
    q1b = {}
    for v in ["age", "elevator", "top"]:
        d = df[df[v].notna()]
        mm = cluster_ols(f"{v} ~ f4", d)
        q1b[v] = dict(est=float(mm.params["f4"]), se=float(mm.bse["f4"]), n=len(d),
                      n_drop=len(df) - len(d))
        q1b[v]["p"] = two_sided_p(q1b[v]["est"], q1b[v]["se"])
        if v == "age":
            w = stats.ttest_ind(d.loc[d.f4 == 1, "age"], d.loc[d.f4 == 0, "age"], equal_var=False)
            q1b[v]["classic"] = f"Welch t = {w.statistic:.3f}, p = {w.pvalue:.3g}(未校正、未考慮同一棟的相關)"
        else:
            chi2, pc, dof, _ = stats.chi2_contingency(pd.crosstab(d["f4"], d[v]), correction=False)
            q1b[v]["classic"] = f"卡方 = {chi2:.3f}, 自由度 {dof}, p = {pc:.3g}(未校正、未考慮同一棟的相關)"

    # ---------------- Holm:雙尾 m = 4;TOST m = 1
    p_holm = holm([p2] + [q1b[v]["p"] for v in ["age", "elevator", "top"]])
    p2_h = p_holm[0]
    for v, ph in zip(["age", "elevator", "top"], p_holm[1:]):
        q1b[v]["p_holm"] = ph
    pt_h = holm([pt])[0]
    cls = classify(b, p2_h, pt_h)
    text = Q1_TEXT[cls]
    if cls == "②":
        text += "而且信賴區間顯示差距確定超過 2%。" if hi95 < L else "但信賴區間不能排除差距小於 2%。"
    if cls == "③":
        text += "而且信賴區間顯示差距確定超過 2%。" if lo95 > U else "但信賴區間不能排除差距小於 2%。"

    # ---------------- 描述統計
    def desc(d: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for name, gg in [("4 樓", d[d.f4 == 1]), ("其他樓層", d[d.f4 == 0])]:
            rows.append({
                "組別": name, "筆數": len(gg), "建物數": gg["building_id"].nunique(),
                "其中 W4(4 樓即頂樓)": int(((gg.bgroup == "W4") & (gg.f4 == 1)).sum()) if name == "4 樓" else "",
                "平均單價(萬/坪)": gg["price_ping"].mean(), "中位數單價(萬/坪)": gg["price_ping"].median(),
                "log 平均": gg["log_price"].mean(), "平均屋齡": gg["age"].mean(),
                "有電梯比例": gg["elevator"].mean(), "頂樓比例": gg["top"].mean(),
            })
        return pd.DataFrame(rows)

    # ---------------- 輸出
    prov = provenance(PLAN, SCRIPT, df)
    md = ["# IN01 t 檢定：現象確認 — 結果", ""] + [f"- {x}" for x in prov] + [""]
    md += ["## Q1:4 樓 vs 其他樓層(判定用:OLS + 以 building_id 為叢集的穩健標準誤)", "",
           f"- f4 係數(log):{b:.5f},叢集穩健標準誤 {se:.5f}",
           f"- 換算成 %:{pct(b):.2f}%(95% CI {pct(lo95):.2f}% ~ {pct(hi95):.2f}%;90% CI {pct(lo90):.2f}% ~ {pct(hi90):.2f}%)",
           f"- 雙尾 p = {p2:.4g}(Holm 調整後 {p2_h:.4g},m = 4)",
           f"- TOST p = {pt:.4g}(Holm 調整後 {pt_h:.4g},m = 1)",
           f"- **分類:{cls} {CLASS_LABEL[cls]}**",
           f"- **固定敘述**:「{text}」",
           "- 這是交易層級的平均差；log 平均差換算的 % 是幾何平均的比例，和下表原始尺度平均單價的比例意義不同。", ""]
    md += ["### 課堂呈現:Welch t 檢定(log_price)", "",
           f"- 4 樓 log 平均 {g4.mean():.4f}(n = {len(g4)});其他樓層 log 平均 {g0.mean():.4f}(n = {len(g0)})",
           f"- t = {welch.statistic:.3f},自由度 {welch_df:.1f},p = {welch.pvalue:.3g}",
           "- Welch t 假設每筆交易獨立，同一棟的交易會讓標準誤偏小，只做呈現；判定以上面的叢集穩健 OLS 為準(兩者點估計相同，只差在標準誤)。", ""]
    md += ["## Q1b:4 樓物件的其他條件(判定用:OLS + 叢集穩健標準誤)", ""]
    rows = []
    for v in ["age", "elevator", "top"]:
        r = q1b[v]
        lo, hi = ci(r["est"], r["se"])
        unit = "年" if v == "age" else "百分點"
        k = 1 if v == "age" else 100
        sig = r["p_holm"] < 0.05
        diff = f"差 {r['est'] * k:.2f} {unit},95% CI {lo * k:.2f} ~ {hi * k:.2f}"
        sent = (f"4 樓物件的{Q1B_NAME[v]}和其他樓層不同({diff}),Q1 的差異可能混入這個條件的影響。" if sig
                else f"沒有證據顯示 4 樓物件的{Q1B_NAME[v]}和其他樓層不同({diff})。")
        rows.append({"變數": Q1B_NAME[v], "效果大小": diff, "雙尾 p": r["p"], "Holm 後 p": r["p_holm"],
                     "缺漏排除": r["n_drop"], "課堂呈現": r["classic"], "固定敘述": sent})
    md += [md_table(pd.DataFrame(rows)), "", "(效果大小的 CI 未做多重比較校正，只做呈現；判定以 Holm 後 p 為準。)", ""]
    md += ["## 描述統計(只做呈現)", "", "兩組建物數相加會大於總建物數(同一棟可能同時有 4 樓與其他樓層的交易)。", "",
           "### 全部", "", md_table(desc(df)), ""]
    for c, name in [("A", "臺北市"), ("F", "新北市")]:
        md += [f"### {name}", "", md_table(desc(df[df.city == c])), ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([g4, g0], tick_labels=["4F", "Other floors"], showfliers=False)
    ax.set_ylabel("log(price per ping)")
    ax.set_title(f"IN01 ({sample})")
    fig.tight_layout()
    fig.savefig(outdir / "盒鬚圖.png", dpi=150)
    plt.close(fig)
    (outdir / "出處.md").write_text(
        "\n".join(["# IN01 圖片出處", ""] + [f"- {x}" for x in prov] + ["", "- `盒鬚圖.png`:4 樓 vs 其他樓層的 log 單價盒鬚圖(不畫離群點)"]),
        encoding="utf-8", newline="\n")
    print(f"IN01 完成({sample},{len(df)} 筆)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "inclass_analysis" / "IN01"))
    a = ap.parse_args()
    main(a.sample, Path(a.outdir))
