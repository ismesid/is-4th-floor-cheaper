# 依據 plan/extra_analysis/EX04_同棟比較/v2.md(tag: EX04-v2-locked)
"""EX04 同棟比較(事後探索):Q7 建物固定效果(主要)、Q7b LMM(描述)、Hausman。

用法:python code/extra_analysis/ex04_within_building.py [--sample confirm|explore] [--outdir 路徑]
需要先跑 IN01、IN03 與 primary_hypotheses(讀取它們的結果)。
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np  # noqa: F401  (patsy 公式用)
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
import design_check  # noqa: E402
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_FORMULA, prepare  # noqa: E402
from report import CLASS_LABEL, L, U, ci, classify, md_table, pct, tost_p, two_sided_p  # noqa: E402

PLAN = "plan/extra_analysis/EX04_同棟比較/v2.md(tag EX04-v2-locked)"
SCRIPT = "code/extra_analysis/ex04_within_building.py"
NEED = ["log_price", "f4", "age", "district", "floor_c", "top", "f1", "f2", "total_floors", "elevator", "tower",
        "area_ping", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish",
        "quarter", "building_id"]
FE_TERMS = ["f4", "f1", "f2", "top", "floor_c", "I(floor_c ** 2)", "elevator:floor_c", "elevator:I(floor_c ** 2)",
            "elevator:top", "np.log(area_ping)", "rooms", "has_park", "has_roof_ext", "has_mezz", "has_other_ext",
            "has_furnish", "C(quarter)"]
INVARIANT = ["district", "elevator", "tower", "total_floors", "has_mgmt"]
SAMPLE_NAME = {"explore": "探索樣本", "confirm": "確認樣本"}
TEXT = {
    "①": "在同一棟建物內比較時，4 樓和其他樓層的價差在 ±2% 內。{c}這是事後探索。",
    "②": "在同一棟建物內比較時，4 樓比較便宜，點估計達 2% 門檻(95% CI 上界{ci}在 −2% 以下)。{c}這是事後探索，需要謹慎解讀。",
    "③": "在同一棟建物內比較時，4 樓比較貴，點估計達 2% 門檻(95% CI 下界{ci}在 +2% 以上)。{c}這是事後探索。",
    "④a": "在同一棟建物內比較時，4 樓略便宜，但點估計小於 2% 的實務門檻。{c}這是事後探索。",
    "④b": "在同一棟建物內比較時，4 樓略貴，但點估計小於 2% 的實務門檻。{c}這是事後探索。",
    "⑤": "同棟比較的資料不足以判斷。這是事後探索。",
}


def read_result(path: Path, sample: str) -> str:
    s = path.read_text(encoding="utf-8")
    assert f"樣本:{SAMPLE_NAME[sample]}" in s, f"{path} 的樣本不是{SAMPLE_NAME[sample]}"
    return s


def main(sample: str, outdir: Path) -> None:
    ana = ROOT / "analysis" / "inclass_analysis"
    s_prim = read_result(ana / "IN03" / "主要假設.md", sample)
    s_in01 = read_result(ana / "IN01" / "結果.md", sample)
    hp2_cls = re.search(r"\| H-P2\(IN03 M5 f4\) \|.*?\| (①|②|③|④a|④b|⑤) ", s_prim).group(1)
    m01 = re.search(r"換算成 %:(-?[\d.]+)%\(95% CI (-?[\d.]+)% ~ (-?[\d.]+)%", s_in01)
    hp2 = pd.read_csv(ana / "IN03" / "hp2.csv", comment="#").iloc[0]
    assert hp2["sample"] == sample

    raw = load_sample(sample, main_only=True)
    df = prepare(raw)
    df = df[df.cov_complete == 1].dropna(subset=NEED).copy()
    if sample == "confirm":
        assert len(df) == 59686, f"M5 樣本 {len(df)} ≠ 59686"
    prov = provenance(PLAN, SCRIPT, df) + ["**事後探索，不能當確認性結論**"]
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------- 樣本說明
    cnt = df.groupby("building_id").size()
    fe = df[df.building_id.isin(cnt[cnt >= 2].index)].copy()
    has4 = fe.groupby("building_id").f4.agg(["max", "min"])
    ident = has4[(has4["max"] == 1) & (has4["min"] == 0)].index
    vary = {v: int((fe.groupby("building_id")[v].nunique() > 1).sum()) for v in INVARIANT}
    n_fallback = int((~df.building_id.str.contains("號")).sum())
    comp = (fe.assign(辨識=fe.building_id.isin(ident)).groupby("bgroup")
            .agg(筆數=("f4", "size"), 建物數=("building_id", "nunique"), 辨識來源建物數=("辨識", lambda s: fe.loc[s.index][s].building_id.nunique())))

    # ---------- Q7 固定效果
    chk = design_check.within_check(FE_TERMS, fe, fe.building_id.values, "f4", eval_env=0)
    yw = fe.log_price - fe.groupby("building_id").log_price.transform("mean")
    if chk["estimable"]:
        Xw = chk["X"]
        rob = sm.OLS(yw.values, Xw.values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(fe.building_id)[0]})
        j = list(Xw.columns).index("f4")
        b_fe, se_fe = float(rob.params[j]), float(rob.bse[j])
        cla = sm.OLS(yw.values, Xw.values).fit()
        N, K, G = len(fe), Xw.shape[1], fe.building_id.nunique()
        v_fe_classic = float(cla.cov_params()[j, j]) * (N - K) / (N - K - G)
        p2, pt = two_sided_p(b_fe, se_fe), tost_p(b_fe, se_fe)
        cls = classify(b_fe, p2, pt)   # m = 1:Holm 調整後等於未調整
        lo, hi = ci(b_fe, se_fe)
        same = ("和 IN03 的 H-P2 分類相同(H-P2 是 m = 2 的 Holm 後分類，門檻不同)。" if cls == hp2_cls
                else f"和 IN03 的 H-P2 分類({hp2_cls})不同(H-P2 是 m = 2 的 Holm 後分類，門檻不同)。")
        text = TEXT[cls].format(c=same, ci="" if (cls == "②" and hi < L) or (cls == "③" and lo > U) else "不")
    else:
        b_fe = se_fe = v_fe_classic = float("nan"); cls = None; text = "同棟比較無法估計。"

    # 驗證：組內轉換 = 建物虛擬變數(只在小樣本上檢查，避免 4 萬個虛擬變數)
    small_ids = fe.building_id.drop_duplicates().iloc[:300]
    sm_df = fe[fe.building_id.isin(small_ids)]
    c2 = design_check.within_check(FE_TERMS, sm_df, sm_df.building_id.values, "f4", eval_env=0)
    if c2["estimable"]:
        y2 = sm_df.log_price - sm_df.groupby("building_id").log_price.transform("mean")
        b_w = sm.OLS(y2.values, c2["X"].values).fit().params[list(c2["X"].columns).index("f4")]
        terms_kept = [t for t in FE_TERMS if t not in c2["dropped"]]
        b_d = smf.ols("log_price ~ " + " + ".join(terms_kept) + " + C(building_id)", data=sm_df).fit().params["f4"]
        assert abs(b_w - b_d) < 1e-8, f"組內轉換與虛擬變數的 f4 不同:{b_w} vs {b_d}"

    # ---------- Q7b LMM
    lmm_err = ""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            lmm = smf.mixedlm(M5_FORMULA, data=df, groups=df["building_id"]).fit(reml=True, method="lbfgs")
        except (np.linalg.LinAlgError, ValueError) as e:   # 估計失敗視為未收斂，不改模型
            lmm, lmm_err = None, f"{type(e).__name__}: {e}"
    conv = lmm is not None and bool(lmm.converged) and not any(issubclass(x.category, ConvergenceWarning) for x in w)
    if conv:
        b_re, se_re = float(lmm.params["f4"]), float(lmm.bse["f4"])
        var_b, var_e = float(lmm.cov_re.iloc[0, 0]), float(lmm.scale)
        icc = var_b / (var_b + var_e)
    else:
        b_re = se_re = var_b = var_e = icc = float("nan")

    # ---------- Hausman
    d_pp = pct(b_fe) - pct(b_re)   # 百分點差 = (e^β_FE − 1)×100 − (e^β_RE − 1)×100
    if conv and chk["estimable"] and v_fe_classic - se_re ** 2 > 0:
        H = (b_fe - b_re) ** 2 / (v_fe_classic - se_re ** 2)
        pH = float(stats.chi2.sf(H, 1))
        haus = (f"固定效果與混合模型的 4 樓係數相差 {d_pp:.2f} 個百分點(Hausman p = {pH:.3g}),表示建物層級的條件和 4 樓有關聯，以固定效果為準。"
                if pH < 0.05 else f"兩種模型的 4 樓係數相差 {d_pp:.2f} 個百分點，沒有明顯差異(Hausman p = {pH:.3g})。")
    else:
        H = pH = float("nan")
        haus = "Hausman 無法計算(" + ("LMM 未收斂" if not conv else "V_FE − V_RE ≤ 0 或固定效果無法估計") + ")。"

    md = ["# EX04 同棟比較 — 結果", ""] + [f"- {x}" for x in prov] + [""]
    md += ["## 樣本", "",
           f"- M5 樣本 {len(df)} 筆；Q7 估計樣本(扣單筆建物)**{len(fe)} 筆、{fe.building_id.nunique()} 棟**",
           f"- 同一棟同時有 4 樓與非 4 樓交易的建物(f4 的辨識來源):{len(ident)} 棟",
           f"- 同棟內「不變」變數實際有變化的建物數:" + "、".join(f"{k} {v}" for k, v in vary.items()) + "(模型項不因此改變)",
           f"- building_id 使用「找不到號」備案的列數:{n_fallback}", "",
           md_table(comp.reset_index()), ""]
    md += ["## Q7 建物固定效果(主要；雙尾 m = 1、TOST m = 1)", "",
           f"- 刪除的 term:{'、'.join(chk['dropped']) or '無'};{chk['reason']}"]
    if chk["estimable"]:
        md += [f"- f4 = {b_fe:.5f}(叢集穩健 se {se_fe:.5f}),**{pct(b_fe):.2f}%**,95% CI {pct(lo):.2f}% ~ {pct(hi):.2f}%",
               f"- 雙尾 p = {p2:.4g};TOST p = {pt:.4g};**分類 {cls} {CLASS_LABEL[cls]}**"]
    md += [f"- **固定敘述**:「{text}」", ""]
    md += ["## Q7b LMM(只做描述，模型標準誤)", "",
           f"- 收斂:{'是' if conv else '未收斂'}" + (f"(估計失敗:{lmm_err})" if lmm_err else "")]
    if conv:
        md += [f"- f4 = {pct(b_re):.2f}%(模型 se {se_re:.5f});建物變異數 {var_b:.4f}、殘差變異數 {var_e:.4f}、ICC {icc:.3f}"]
    md += ["", "## Hausman(診斷)", "", f"- H = {H:.3f},p = {pH:.3g}" if not math.isnan(H) else "- 無法計算",
           f"- **敘述**:「{haus}」", "- Q7 與 Q7b 的樣本不同(Q7b 含單筆建物)。", ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    rows = [("IN01 Q1 (unadjusted)", float(m01.group(1)), float(m01.group(2)), float(m01.group(3)))]
    l2, h2 = ci(float(hp2.estimate), float(hp2.se))
    rows.append(("IN03 M5 (H-P2)", pct(hp2.estimate), pct(l2), pct(h2)))
    if chk["estimable"]:
        rows.append(("EX04 Q7 building FE", pct(b_fe), pct(lo), pct(hi)))
    if conv:
        lr, hr = ci(b_re, se_re); rows.append(("EX04 Q7b LMM", pct(b_re), pct(lr), pct(hr)))
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, (lab, e, a, b) in enumerate(rows):
        ax.errorbar(e, i, xerr=[[e - a], [b - e]], fmt="o", capsize=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=0.8); ax.axvspan(-2, 2, color="gray", alpha=0.1); ax.set_xlabel("4F effect (%)")
    fig.tight_layout(); fig.savefig(outdir / "係數比較.png", dpi=150); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# EX04 圖片出處", ""] + [f"- {x}" for x in prov] + [
        "", "- `係數比較.png`:IN01 Q1、IN03 M5、EX04 Q7、Q7b 的 4 樓係數(%)與 95% CI;IN01、IN03 數值由程式讀檔"]),
        encoding="utf-8", newline="\n")
    print(f"EX04 完成({sample});Q7 {cls}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "extra_analysis" / "EX04"))
    a = ap.parse_args()
    main(a.sample, Path(a.outdir))
