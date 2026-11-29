# 依據 plan/inclass_analysis/IN02_雙因子ANOVA_忌諱與電梯/v7.md(tag: IN02-v7-locked)
"""IN02 雙因子 ANOVA:忌諱還是電梯(主要假設 H-P1)。

用法:python code/inclass_analysis/in02_anova.py [--sample confirm|explore] [--outdir 路徑]
執行順序:IN01 → IN02 → IN03 → primary_hypotheses → IN04 → primary_hypotheses。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np  # noqa: F401  (patsy 公式用)
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
from load import load_sample, provenance  # noqa: E402
from m5_spec import prepare  # noqa: E402
from report import CLASS_LABEL, ci, classify, holm, md_table, pct, tost_p, two_sided_p  # noqa: E402
from statements import D_E7_ADJ, with_ci  # noqa: E402

PLAN = "plan/inclass_analysis/IN02_雙因子ANOVA_忌諱與電梯/v7.md(tag IN02-v7-locked)"
SCRIPT = "code/inclass_analysis/in02_anova.py"
T4, T5 = "C(floor)[T.4]", "C(floor)[T.5]"
I4, I5 = "C(floor)[T.4]:C(bgroup)[T.W5]", "C(floor)[T.5]:C(bgroup)[T.W5]"


def lincomb(res, weights: dict) -> tuple[float, float]:
    names = list(res.params.index)
    r = np.zeros(len(names))
    for k, w in weights.items():
        assert k in names, f"係數 {k} 不存在"
        r[names.index(k)] = w
    t = res.t_test(r)
    return float(np.squeeze(t.effect)), float(np.squeeze(t.sd))


def fit_cluster(formula, d):
    return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["building_id"])[0]})


def write_csv(path: Path, prov: list[str], df: pd.DataFrame) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for x in prov:
            f.write(f"# {x}\n")
        df.to_csv(f, index=False, lineterminator="\n")


def main(sample: str, outdir: Path) -> None:
    raw = load_sample(sample, main_only=True)
    df = prepare(raw)
    df = df[df["floor"].isin([3, 4, 5]) & df["bgroup"].isin(["W5", "E7"])].copy()
    n0 = len(df)
    df = df[df["log_price"].notna()].copy()
    n_drop_lp = n0 - len(df)
    df["floor"] = df["floor"].astype(int)
    outdir.mkdir(parents=True, exist_ok=True)
    prov = provenance(PLAN, SCRIPT, df)

    res = fit_cluster("log_price ~ C(floor) * C(bgroup)", df)
    d_e7, se_e7 = lincomb(res, {T4: 1, T5: -0.5})
    d_w5, se_w5 = lincomb(res, {T4: 1, T5: -0.5, I4: 1, I5: -0.5})
    did, se_did = lincomb(res, {I4: 1})
    wald = res.wald_test(f"{I4} = 0, {I5} = 0", use_f=False, scalar=True)
    p_int = float(wald.pvalue)

    # Q2c:同一樣本(E7 3/4/5、cov_complete)上未調整與調整後
    e7 = df[(df["bgroup"] == "E7") & (df["cov_complete"] == 1)].copy()
    n_cov_drop = int(((df["bgroup"] == "E7") & (df["cov_complete"] != 1)).sum())
    r_same = fit_cluster("log_price ~ C(floor)", e7)
    a_est, _ = lincomb(r_same, {T4: 1, T5: -0.5})
    r_adj = fit_cluster("log_price ~ C(floor) + age + I(age ** 2) + C(district) + C(quarter)", e7)
    adj, se_adj = lincomb(r_adj, {T4: 1, T5: -0.5})

    # 次要族：雙尾 m = 3,TOST m = 1
    p_adj, p_did = two_sided_p(adj, se_adj), two_sided_p(did, se_did)
    ph = holm([p_int, p_adj, p_did])
    pt_adj = tost_p(adj, se_adj)
    pt_adj_h = holm([pt_adj])[0]
    cls_adj = classify(adj, ph[1], pt_adj_h)
    lo_a, hi_a = ci(adj, se_adj)
    adj_text = with_ci(D_E7_ADJ, cls_adj, lo_a, hi_a)

    a, b = pct(a_est) , pct(adj)
    c = b - a
    if (a < 0) != (b < 0):
        comp = f"控制條件後，E7 的 4 樓估計由 {a:.2f}% 變為 {b:.2f}%,方向改變，D_E7 的結果受建物組成差異影響。"
    elif abs(c) < 1:
        comp = f"在同一樣本上，控制屋齡、地段、季別後，E7 的 4 樓凹陷估計由 {a:.2f}% 變為 {b:.2f}%(變化 {c:.2f} 個百分點)，控制條件對估計的影響很小。"
    elif abs(b) < abs(a):
        comp = f"在同一樣本上，控制屋齡、地段、季別後，E7 的 4 樓凹陷估計由 {a:.2f}% 變為 {b:.2f}%(變化 {c:.2f} 個百分點),未調整的 D_E7 有一部分可能來自建物組成差異。"
    else:
        comp = f"在同一樣本上，控制屋齡、地段、季別後，E7 的 4 樓估計由 {a:.2f}% 變為 {b:.2f}%(變化 {c:.2f} 個百分點),建物組成差異可能遮住了一部分效果。"

    lo_d, hi_d = ci(did, se_did)
    xd = f"{pct(did):.2f}%,95% CI {pct(lo_d):.2f}% ~ {pct(hi_d):.2f}%"
    if ph[2] < 0.05 and did < 0:
        did_text = f"從 3 樓到 4 樓，無電梯公寓比有電梯大樓多掉 {abs(pct(did)):.2f}%(95% CI {pct(lo_d):.2f}% ~ {pct(hi_d):.2f}%),和電梯說(爬樓梯)一致。"
    elif ph[2] < 0.05:
        did_text = f"從 3 樓到 4 樓，無電梯公寓比有電梯大樓掉得少(差 {xd}),和電梯說不一致。"
    else:
        did_text = f"沒有證據顯示從 3 樓到 4 樓，無電梯公寓和有電梯大樓的變化不同(差 {xd})。"
    int_text = ("樓層的影響在 W5、E7 兩組不同。這個差異同時可能來自爬樓梯、W5 的 5 樓是頂樓、公寓與大樓的其他差異，不單獨證明電梯說；電梯說的檢定見 IN03 的 Q3c。"
                if ph[0] < 0.05 else "沒有證據顯示樓層的影響在兩組不同。")

    # 輸出 hp1.csv、did34.csv
    write_csv(outdir / "hp1.csv", prov, pd.DataFrame([dict(
        hypothesis="H-P1", estimate=d_e7, se=se_e7, n=int((df.bgroup == "E7").sum()),
        n_buildings=int(df.loc[df.bgroup == "E7", "building_id"].nunique()), sample=sample, plan="IN02 v7")]))
    write_csv(outdir / "did34.csv", prov, pd.DataFrame([dict(
        estimate=did, se=se_did, p=p_did, p_holm=ph[2], sample=sample, plan="IN02 v7")]))

    # 課堂呈現
    classic = smf.ols("log_price ~ C(floor) * C(bgroup)", data=df).fit()
    aov = anova_lm(classic, typ=2)
    cells = [g["log_price"].values for _, g in df.groupby(["bgroup", "floor"])]
    lev = stats.levene(*cells, center="median")
    tuk = {g: pairwise_tukeyhsd(d["log_price"], d["floor"]) for g, d in df.groupby("bgroup")}

    # 6 格表
    cell = (df.groupby(["bgroup", "floor"])
            .agg(筆數=("log_price", "size"), 建物數=("building_id", "nunique"), log平均=("log_price", "mean"))
            .reset_index())
    tf_dist = (df[df.bgroup == "E7"].assign(總樓層=lambda x: pd.cut(x.total_floors, [6, 10, 15, 20, 200],
                                                                  labels=["7–10", "11–15", "16–20", "21+"]))
               .groupby(["floor", "總樓層"], observed=False).size().unstack(fill_value=0))

    lo95, hi95 = ci(d_e7, se_e7)
    lo90, hi90 = ci(d_e7, se_e7, 0.90)
    lo_w, hi_w = ci(d_w5, se_w5)
    md = ["# IN02 雙因子 ANOVA — 結果", ""] + [f"- {x}" for x in prov] + [""]
    md += [f"- 因 log_price 缺漏刪除:{n_drop_lp} 筆;Q2c 因 cov_complete 排除:{n_cov_drop} 筆", ""]
    md += ["## 6 格筆數、建物數與 log 平均", "", md_table(cell), ""]
    md += ["## E7 三格的總樓層分布(只有筆數)", "", md_table(tf_dist, index=True), ""]
    md += ["## H-P1:D_E7(判定用 OLS,叢集穩健標準誤)", "",
           f"- D_E7 = {d_e7:.5f}(se {se_e7:.5f}),{pct(d_e7):.2f}%,95% CI {pct(lo95):.2f}% ~ {pct(hi95):.2f}%,90% CI {pct(lo90):.2f}% ~ {pct(hi90):.2f}%",
           f"- 雙尾 p = {two_sided_p(d_e7, se_e7):.4g}、TOST p = {tost_p(d_e7, se_e7):.4g}(**未校正**;Holm 調整、分類與固定敘述見 `analysis/inclass_analysis/IN03/主要假設.md`)", ""]
    md += ["## D_W5(只做描述)", "",
           f"- D_W5 = {pct(d_w5):.2f}%,95% CI {pct(lo_w):.2f}% ~ {pct(hi_w):.2f}%",
           "- W5 的 5 樓是頂樓，頂樓折價會讓 D_W5 偏向正值，因此 D_W5 不用來判斷忌諱。", ""]
    sec = pd.DataFrame([
        dict(檢定="Q2b 交互作用 Wald χ²(2 df)", 估計="", 雙尾p=p_int, Holm後p=ph[0], 敘述=int_text),
        dict(檢定="Q2c D_E7_adj", 估計=f"{pct(adj):.2f}%(95% CI {pct(lo_a):.2f}% ~ {pct(hi_a):.2f}%)",
             雙尾p=p_adj, Holm後p=ph[1], 敘述=f"{cls_adj} {CLASS_LABEL[cls_adj]}(TOST p {pt_adj:.3g},Holm 後 {pt_adj_h:.3g}):{adj_text}"),
        dict(檢定="Q2d DiD₃₄", 估計=xd, 雙尾p=p_did, Holm後p=ph[2], 敘述=did_text),
    ])
    md += ["## 次要分析(一族：雙尾 m = 3、TOST m = 1)", "", md_table(sec), "",
           f"- **組成差異**:{comp}", "",
           "D_E7 與 D_E7_adj 的分類不同族、不同 m,並列只做呈現。", ""]
    md += ["## 課堂呈現(未校正、未考慮同一棟的相關；不使用「顯著」一詞)", "",
           "### 雙因子 ANOVA(古典 OLS,Type II)", "", md_table(aov.reset_index().rename(columns={"index": "來源"})), "",
           f"### Levene 檢定(6 格，中位數):W = {lev.statistic:.3f},p = {lev.pvalue:.3g}", ""]
    for g, t in tuk.items():
        md += [f"### Tukey HSD({g})", "", "```", str(t.summary()), "```", ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    # 圖
    fig, ax = plt.subplots(figsize=(5, 4))
    names = list(res.params.index)
    for g, lab in [("E7", "E7 (elevator, ≥7F)"), ("W5", "W5 (walk-up, 5F)")]:
        ys, ls, hs = [], [], []
        for f in (3, 4, 5):
            w = {"Intercept": 1}
            if f != 3:
                w[f"C(floor)[T.{f}]"] = 1
            if g == "W5":
                w["C(bgroup)[T.W5]"] = 1
                if f != 3:
                    w[f"C(floor)[T.{f}]:C(bgroup)[T.W5]"] = 1
            e, s = lincomb(res, w)
            ys.append(e); ls.append(e - 1.96 * s); hs.append(e + 1.96 * s)
        ax.errorbar([3, 4, 5], ys, yerr=[np.array(ys) - ls, np.array(hs) - ys], marker="o", capsize=3, label=lab)
    ax.set_xticks([3, 4, 5]); ax.set_xlabel("floor"); ax.set_ylabel("mean log price (cluster-robust 95% CI)")
    ax.legend(); fig.tight_layout(); fig.savefig(outdir / "交互作用圖.png", dpi=150); plt.close(fig)
    fig = sm.qqplot(res.resid, line="s"); fig.savefig(outdir / "殘差QQ.png", dpi=120); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# IN02 圖片出處", ""] + [f"- {x}" for x in prov] + [
        "", "- `交互作用圖.png`:W5、E7 的 3/4/5 樓格平均與叢集穩健 95% CI",
        "- `殘差QQ.png`:判定用模型殘差 QQ plot"]), encoding="utf-8", newline="\n")
    print(f"IN02 完成({sample})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "inclass_analysis" / "IN02"))
    a = ap.parse_args()
    main(a.sample, Path(a.outdir))
