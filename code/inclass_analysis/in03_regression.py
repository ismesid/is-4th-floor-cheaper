# 依據 plan/inclass_analysis/IN03_複迴歸_控制條件/v6.md(tag: IN03-v6-locked)
"""IN03 複迴歸：控制條件後的 4 樓效果(主要假設 H-P2)。

用法:python code/inclass_analysis/in03_regression.py [--sample confirm|explore] [--outdir 路徑]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
from load import load_sample, provenance  # noqa: E402
from m5_spec import F2, F4, ORDER, formula, prepare  # noqa: E402
from report import ci, holm, md_table, pct, two_sided_p  # noqa: E402

PLAN = "plan/inclass_analysis/IN03_複迴歸_控制條件/v6.md(tag IN03-v6-locked)"
SCRIPT = "code/inclass_analysis/in03_regression.py"
M5_VARS = ["log_price", "f4", "age", "district", "floor_c", "top", "f1", "f2", "total_floors", "elevator",
           "tower", "area_ping", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext",
           "has_furnish", "quarter", "building_id"]
EF, EF2 = "elevator:floor_c", "elevator:I(floor_c ** 2)"


def fitc(f, d):
    return smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["_g"]})


def write_csv(path, prov, df):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for x in prov:
            fh.write(f"# {x}\n")
        df.to_csv(fh, index=False, lineterminator="\n")


def main(sample: str, outdir: Path) -> None:
    raw = load_sample(sample, main_only=True)
    n_main_cov = int((raw["cov_complete"] == True).sum())  # noqa: E712
    df = prepare(raw)
    df = df[df["cov_complete"] == 1]
    df = df.dropna(subset=[c for c in M5_VARS if c in df]).copy()
    assert len(df) == n_main_cov, f"M5 樣本 {len(df)} ≠ main & cov_complete {n_main_cov}"
    df["_g"] = pd.factorize(df["building_id"])[0]
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "診斷").mkdir(exist_ok=True)
    prov = provenance(PLAN, SCRIPT, df)

    # M5 設計矩陣必須滿秩(秩不足時停止，不讓 statsmodels 用 pinv 靜默估計)
    X5 = smf.ols(formula("M5"), data=df).fit().model.exog
    assert np.linalg.matrix_rank(X5) == X5.shape[1], "M5 設計矩陣秩不足，停止(需寫偏離版本)"

    # M1–M5
    fits = {m: fitc(formula(m), df) for m in ORDER}
    rows, prev = [], None
    for m in ORDER:
        r = fits[m]
        b, se = float(r.params[F4]), float(r.bse[F4])
        lo, hi = ci(b, se)
        rows.append(dict(模型=m, f4_pct=pct(b), CI下=pct(lo), CI上=pct(hi),
                         變化_百分點="" if prev is None else pct(b) - prev, 筆數=int(r.nobs)))
        prev = pct(b)
    coef_tab = pd.DataFrame(rows)
    names = {"M2": "屋齡", "M3": "地段", "M4a": "樓層位置", "M4b": "電梯與建物型態", "M5": "其他條件"}
    q3b = [f"加入{names[rows[i]['模型']]}後，4 樓係數由 {rows[i-1]['f4_pct']:.2f}% 變為 {rows[i]['f4_pct']:.2f}%(變化 {rows[i]['變化_百分點']:.2f} 個百分點)。這個變化和加入順序有關，只做描述。"
           for i in range(1, len(rows))]

    m5 = fits["M5"]
    b5, se5 = float(m5.params[F4]), float(m5.bse[F4])
    write_csv(outdir / "hp2.csv", prov, pd.DataFrame([dict(
        hypothesis="H-P2", estimate=b5, se=se5, n=int(m5.nobs), n_buildings=int(df["building_id"].nunique()),
        sample=sample, plan="IN03 v6")]))

    # Q3d
    q3d = []
    for cond, drop, theory in [("屋齡", ["age", "I(age ** 2)"], "屋齡說"), ("地段(行政區)", ["C(district)"], "地段說")]:
        r = fitc(formula("M5", drop=drop), df)
        bd, sd = float(r.params[F4]), float(r.bse[F4])
        lo, hi = ci(bd, sd)
        d = pct(bd) - pct(b5)
        if d <= -1:
            t = f"在其他條件(含電梯)都已控制時，不控制{cond}會讓 4 樓係數再低 {abs(d):.2f} 個百分點;{cond}獨有的部分解釋了一部分 4 樓的價差，和{theory}一致。"
        elif d >= 1:
            t = f"在其他條件(含電梯)都已控制時，不控制{cond}反而讓 4 樓係數高 {d:.2f} 個百分點;{cond}獨有的部分沒有解釋 4 樓的折價。"
        else:
            t = f"在其他條件(含電梯)都已控制時，{cond}獨有的部分對 4 樓係數的影響很小(變化小於 1 個百分點)。"
        q3d.append(dict(對照=f"M5 拿掉{cond}", f4_pct=pct(bd), CI下=pct(lo), CI上=pct(hi), d_百分點=d, 固定敘述=t))

    # 次要族:f2、Q3c(雙尾 m = 2)
    bf2, sf2 = float(m5.params[F2]), float(m5.bse[F2])
    p_f2 = two_sided_p(bf2, sf2)
    w = m5.wald_test(f"{EF} = 0, {EF2} = 0", use_f=False, scalar=True)
    p_q3c = float(w.pvalue)
    ph = holm([p_f2, p_q3c])
    names_p = list(m5.params.index)
    rv = np.zeros(len(names_p)); rv[names_p.index(EF)] = 2; rv[names_p.index(EF2)] = -4
    tt = m5.t_test(rv)
    d35, sd35 = float(np.squeeze(tt.effect)), float(np.squeeze(tt.sd))
    l35, h35 = ci(d35, sd35)
    lo2, hi2 = ci(bf2, sf2)
    f2_text = (("2 樓在控制條件後較便宜" if bf2 < 0 else "2 樓較貴") if ph[0] < 0.05
               else "沒有證據顯示 2 樓和其他樓層不同")
    if ph[1] < 0.05 and d35 > 0:
        q3c_text = "從 3 樓到 5 樓，無電梯建物的樓層趨勢(不含頂樓與 4 樓本身的效果)比有電梯建物低，樓層的影響因電梯而不同，和電梯說一致。"
    elif ph[1] < 0.05:
        q3c_text = "樓層的影響因電梯而不同，但方向和電梯說相反(從 3 樓到 5 樓，無電梯建物的樓層趨勢不比有電梯建物低)。"
    else:
        q3c_text = "沒有證據顯示樓層的影響因電梯而不同。"
    if ph[1] < 0.05:
        q3c_text += f"(Δ₃₅ 的 95% CI {'含' if l35 <= 0 <= h35 else '不含'} 0)"

    # 診斷
    classic = smf.ols(formula("M5"), data=df).fit()
    X = pd.DataFrame(classic.model.exog, columns=classic.model.exog_names)
    nonfe = [c for c in X.columns if not c.startswith(("C(district)", "C(quarter)")) and c != "Intercept"]
    vif = pd.DataFrame([dict(項=c, VIF=variance_inflation_factor(X.values, X.columns.get_loc(c))) for c in nonfe])
    vif["VIF>10"] = np.where(vif["VIF"] > 10, "是", "")
    bp = het_breuschpagan(classic.resid, classic.model.exog)
    cooks = classic.get_influence().cooks_distance[0]
    n = int(classic.nobs)
    out_ids = df.loc[cooks > 4 / n, "編號"]
    write_csv(outdir / "cooks_outliers.csv", prov, pd.DataFrame({"編號": out_ids.values}))
    aic = pd.DataFrame([dict(模型=m, AIC=smf.ols(formula(m), data=df).fit().aic) for m in ORDER])
    f34 = smf.ols(formula("M4b"), data=df).fit().compare_f_test(smf.ols(formula("M3"), data=df).fit())

    md = ["# IN03 複迴歸 — 結果", ""] + [f"- {x}" for x in prov] + [""]
    md += [f"- 樣本：確認樣本(或試跑樣本)`main & cov_complete`,{n} 筆、{df['building_id'].nunique()} 棟(assert 通過)", ""]
    md += ["## Q3b:M1–M5 的 f4(叢集穩健 95% CI)", "", md_table(coef_tab), ""] + [f"- {t}" for t in q3b] + [""]
    md += ["## H-P2:M5 的 f4", "",
           f"- f4 = {b5:.5f}(se {se5:.5f}),{pct(b5):.2f}%;雙尾 p(**未校正**)= {two_sided_p(b5, se5):.4g}",
           "- Holm 調整、分類與固定敘述見 `主要假設.md`。", ""]
    md += ["## Q3d:屋齡說、地段說的對照(只做描述，不進 Holm;d 只有點估計)", "", md_table(pd.DataFrame(q3d)), "",
           "Q3d 只量到屋齡、地段和其他變數(特別是電梯)不重疊的部分，可能比 Q3b 的逐步變化小。", ""]
    md += ["## 次要分析(一族：雙尾 m = 2、TOST m = 0)", "",
           md_table(pd.DataFrame([
               dict(檢定="f2(M5)", 估計=f"{pct(bf2):.2f}%(95% CI {pct(lo2):.2f}% ~ {pct(hi2):.2f}%)", 雙尾p=p_f2, Holm後p=ph[0], 敘述=f2_text),
               dict(檢定="Q3c 電梯交互作用 Wald χ²(2 df)", 估計=f"Δ₃₅ = {d35:.4f}(95% CI {l35:.4f} ~ {h35:.4f},log 尺度，只做呈現)", 雙尾p=p_q3c, Holm後p=ph[1], 敘述=q3c_text),
           ])), ""]
    md += ["## 診斷(M5,古典 OLS)", "", "### VIF(完整設計矩陣，只報告非固定效果欄位)", "", md_table(vif), "",
           "樓層項與其平方、交互作用的 VIF 高是結構性的。", "",
           f"- Breusch–Pagan:LM = {bp[0]:.2f},p = {bp[1]:.3g}(已用叢集穩健標準誤，不另外處理)",
           f"- Cook's D > 4/n(n = {n}):{len(out_ids)} 筆(清單見 `cooks_outliers.csv`,供 IN04 S7)",
           f"- M3 vs M4b 古典 F 檢定:F = {f34[0]:.2f},p = {f34[1]:.3g},自由度差 {int(f34[2])}(只做呈現)", "",
           "### AIC(古典 OLS,只做呈現)", "", md_table(aic), ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(range(len(rows)), coef_tab.f4_pct, yerr=[coef_tab.f4_pct - coef_tab.CI下, coef_tab.CI上 - coef_tab.f4_pct],
                marker="o", capsize=3)
    ax.axhline(0, color="gray", lw=0.8); ax.axhspan(-2, 2, color="gray", alpha=0.1)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(ORDER); ax.set_ylabel("4F coefficient (%)")
    fig.tight_layout(); fig.savefig(outdir / "係數變化.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(classic.fittedvalues, classic.resid, s=2, alpha=0.3); ax.set_xlabel("fitted"); ax.set_ylabel("residual")
    fig.tight_layout(); fig.savefig(outdir / "診斷" / "殘差對配適值.png", dpi=120); plt.close(fig)
    fig = sm.qqplot(classic.resid, line="s"); fig.savefig(outdir / "診斷" / "QQ.png", dpi=120); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# IN03 圖片出處", ""] + [f"- {x}" for x in prov] + [
        "", "- `係數變化.png`:M1–M5 的 f4(%)與 95% CI,灰帶為 ±2%",
        "- `診斷/殘差對配適值.png`、`診斷/QQ.png`:M5 古典 OLS 殘差"]), encoding="utf-8", newline="\n")
    print(f"IN03 完成({sample})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "inclass_analysis" / "IN03"))
    a = ap.parse_args()
    main(a.sample, Path(a.outdir))
