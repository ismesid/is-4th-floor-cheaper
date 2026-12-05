# 依據 plan/extra_analysis/EX07_行政區4樓效果異質性/v2.md(tag: EX07-v2-locked)
"""EX07 4 樓效果在各行政區是否不同(事後探索)。

第一階段：各行政區 M5(拿掉 C(district)),建物叢集穩健標準誤。
第二階段：行政區層級的隨機效果模型(REML,DL 起始、Fisher scoring,不收斂改用 DL),
         Cochran's Q、I²、95% 預測區間、經驗貝氏估計；6.2b 敏感度(f4 ≥ 100 筆)。
對照：單階段 MixedLM(行政區的 f4 隨機斜率),只做描述。

用法:python code/extra_analysis/ex07_district_slope.py [--sample confirm|explore] [--outdir 路徑]
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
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
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
import design_check  # noqa: E402
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_TERMS, formula, prepare  # noqa: E402
from report import L, U, md_table, pct  # noqa: E402

PLAN = "plan/extra_analysis/EX07_行政區4樓效果異質性/v2.md(tag EX07-v2-locked)"
SCRIPT = "code/extra_analysis/ex07_district_slope.py"
M5_VARS = ["log_price", "f4", "age", "district", "floor_c", "top", "f1", "f2", "total_floors", "elevator",
           "tower", "area_ping", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext",
           "has_furnish", "quarter", "building_id"]
MIN_F4, MIN_B4, SENS_F4, MIN_K = 30, 10, 100, 10
HEADER = "**事後探索，不能當確認性結論**"
TAIL = "差異的原因無法由本分析判斷，不能解讀成各區忌諱強弱不同。這是事後探索，不改變主要假設二的結論。"


def stage1(d: pd.DataFrame) -> dict:
    terms = [t for t in M5_TERMS if t != "C(district)"]
    chk = design_check.check(terms, d, "f4", eval_env=0)
    if not chk["estimable"]:
        return dict(b=np.nan, s=np.nan, dropped="、".join(chk["dropped"]), note=f"無法估計:{chk['reason']}")
    r = smf.ols("log_price ~ " + " + ".join(chk["terms"]), data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["building_id"])[0]})
    return dict(b=float(r.params["f4"]), s=float(r.bse["f4"]), dropped="、".join(chk["dropped"]), note="")


def random_effects(b: np.ndarray, s: np.ndarray) -> dict:
    """v2 第 6.2 節：DL 起始、REML Fisher scoring;1,000 次未收斂改用 DL。"""
    K = len(b)
    v = 1 / s ** 2
    mu_fe = np.sum(v * b) / np.sum(v)
    Q = float(np.sum(v * (b - mu_fe) ** 2))
    p_q = float(stats.chi2.sf(Q, K - 1))
    I2 = max(0.0, (Q - (K - 1)) / Q) if Q > 0 else 0.0
    tau2_dl = max(0.0, (Q - (K - 1)) / (np.sum(v) - np.sum(v ** 2) / np.sum(v)))
    tau2, conv, it = tau2_dl, False, 0
    for it in range(1, 1001):
        w = 1 / (s ** 2 + tau2)
        mu = np.sum(w * b) / np.sum(w)
        new = max(0.0, float(np.sum(w ** 2 * ((b - mu) ** 2 - s ** 2)) / np.sum(w ** 2) + 1 / np.sum(w)))
        if abs(new - tau2) < 1e-10:
            tau2, conv = new, True
            break
        tau2 = new
    method = f"REML(Fisher scoring,{it} 次收斂)" if conv else "DL(REML 1,000 次未收斂)"
    if not conv:
        tau2 = tau2_dl
    w = 1 / (s ** 2 + tau2)
    mu = float(np.sum(w * b) / np.sum(w))
    se_mu = float(np.sum(w) ** -0.5)
    tcrit = stats.t.ppf(0.975, K - 2)
    half = tcrit * math.sqrt(tau2 + se_mu ** 2)
    shrink = tau2 / (tau2 + s ** 2)
    eb = mu + shrink * (b - mu)
    eb_se = np.sqrt(tau2 * s ** 2 / (tau2 + s ** 2))
    return dict(K=K, Q=Q, p_q=p_q, I2=I2, tau2=tau2, tau2_dl=tau2_dl, method=method, mu=mu, se_mu=se_mu,
                pi=(mu - half, mu + half), eb=eb, eb_se=eb_se)


def statement(re: dict) -> str:
    lo, hi = re["pi"]
    pi = f"預測區間 {pct(lo):.2f}% ~ {pct(hi):.2f}%"
    if re["p_q"] < 0.05 and (lo < L or hi > U):
        return f"延伸檢查中，各行政區的 4 樓效果有差異，部分地區的 4 樓效果可能超出 ±2%({pi})。{TAIL}"
    if re["p_q"] < 0.05:
        return f"延伸檢查中，各行政區的 4 樓效果有統計上的差異，但預測區間在 ±2% 內({pi})。{TAIL}"
    return f"延伸檢查中，沒有證據顯示 4 樓效果因行政區而不同({pi})。這是事後探索，不改變主要假設二的結論。"


def main(sample: str, outdir: Path) -> None:
    raw = load_sample(sample, main_only=True)
    n_main_cov = int((raw["cov_complete"] == True).sum())  # noqa: E712
    df = prepare(raw)
    df = df[df["cov_complete"] == 1].dropna(subset=M5_VARS).copy()
    assert len(df) == n_main_cov, f"M5 樣本 {len(df)} ≠ main & cov_complete {n_main_cov}"
    prov = provenance(PLAN, SCRIPT, df)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dist, d in df.groupby("district", sort=True):
        n4 = int(d.f4.sum())
        b4 = int(d.loc[d.f4 == 1, "building_id"].nunique())
        row = dict(行政區=dist, 筆數=len(d), 建物數=int(d.building_id.nunique()), f4筆數=n4, 有4樓建物數=b4,
                   **{f"{g}筆數": int((d.bgroup == g).sum()) for g in ("E7", "W4", "W5", "other")})
        if n4 < MIN_F4 or b4 < MIN_B4:
            row.update(b=np.nan, s=np.nan, dropped="", note=f"未達門檻({MIN_F4} 筆 / {MIN_B4} 棟)")
        else:
            row.update(stage1(d))
        row["納入"] = bool(np.isfinite(row["b"]))
        rows.append(row)
    T = pd.DataFrame(rows)
    inc = T[T.納入].reset_index(drop=True)
    md = ["# EX07 4 樓效果在各行政區是否不同 — 結果", "", HEADER, ""] + [f"- {x}" for x in prov] + [""]
    md += [f"- 確認樣本 M5 樣本 {len(df)} 筆;實際出現的行政區 {len(T)} 區(臺北市 {int(T.行政區.str.startswith('A|').sum())}、"
           f"新北市 {int(T.行政區.str.startswith('F|').sum())});納入第一階段估計 {len(inc)} 區", ""]
    show = T.copy()
    show["b_pct"] = show.b.map(lambda x: pct(x) if np.isfinite(x) else np.nan)
    show["s"] = show.s
    md += ["## 第一階段：各行政區(建物叢集穩健標準誤)", "",
           md_table(show[["行政區", "筆數", "建物數", "f4筆數", "有4樓建物數", "E7筆數", "W4筆數", "W5筆數", "other筆數",
                          "b_pct", "s", "dropped", "note"]]), ""]

    if len(inc) < MIN_K:
        md += [f"**納入的行政區 {len(inc)} 區 < {MIN_K},不做第二階段(v2 第 6.2 節)。**"]
        (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
        print("K < 10,停止"); return
    re = random_effects(inc.b.values, inc.s.values)
    inc["EB_pct"] = [pct(x) for x in re["eb"]]
    lo, hi = re["pi"]
    md += ["## 第二階段：行政區層級隨機效果模型(主要)", "",
           md_table(pd.DataFrame([dict(K=re["K"], Q=re["Q"], Q的p=re["p_q"], I2=re["I2"], τ=math.sqrt(re["tau2"]),
                                       τ2_DL=re["tau2_dl"], τ2估計=re["method"], μ_pct=pct(re["mu"]),
                                       μ_CI下=pct(re["mu"] - 1.96 * re["se_mu"]), μ_CI上=pct(re["mu"] + 1.96 * re["se_mu"]),
                                       預測區間下=pct(lo), 預測區間上=pct(hi))])), "",
           "- μ 是各區效果的平均(依精確度加權),和 IN03 M5 的 f4 不是同一個估計對象，不和 H-P2 比較、不做 TOST 與分類。",
           f"- 原始估計範圍 {inc.b.map(pct).min():.2f}% ~ {inc.b.map(pct).max():.2f}%;經驗貝氏(收縮)後 "
           f"{inc.EB_pct.min():.2f}% ~ {inc.EB_pct.max():.2f}%(只描述)", ""]

    sens = inc[inc.f4筆數 >= SENS_F4].reset_index(drop=True)
    sens_txt = ""
    if len(sens) < MIN_K:
        md += ["## 6.2b 敏感度(f4 ≥ 100 筆，只做呈現)", "", f"- 只有 {len(sens)} 區，< {MIN_K},不做。", ""]
    else:
        rs = random_effects(sens.b.values, sens.s.values)
        md += ["## 6.2b 敏感度(f4 ≥ 100 筆，只做呈現)", "",
               md_table(pd.DataFrame([dict(K=rs["K"], Q=rs["Q"], Q的p=rs["p_q"], I2=rs["I2"], τ=math.sqrt(rs["tau2"]),
                                           τ2估計=rs["method"], μ_pct=pct(rs["mu"]), 預測區間下=pct(rs["pi"][0]),
                                           預測區間上=pct(rs["pi"][1]))])), ""]
        if (rs["p_q"] < 0.05) != (re["p_q"] < 0.05):
            sens_txt = f"這個結果受小行政區影響(只用 4 樓交易 ≥ 100 筆的行政區時，Q 的 p = {rs['p_q']:.3g})。"

    # 單階段 MixedLM(只做描述)
    sub = df[df.district.isin(inc.行政區)].copy()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            mm = smf.mixedlm(formula("M5"), sub, groups="district", re_formula="0 + f4").fit(reml=True, method=["lbfgs"])
            if not np.isfinite(mm.llf):
                # lbfgs 回報收斂但對數概似非有限 = 數值失敗(v2 第 6.3 節：照實報告，不報估計值)
                one = dict(收斂=bool(mm.converged), 對數概似=float(mm.llf), f4_pct=np.nan, τ=np.nan, 警告數=len(wl),
                           說明="數值失敗(對數概似非有限)，估計值不可用")
            else:
                one = dict(收斂=bool(mm.converged), 對數概似=float(mm.llf), f4_pct=pct(float(mm.params["f4"])),
                           τ=math.sqrt(max(0.0, float(np.asarray(mm.cov_re)[0, 0]))), 警告數=len(wl), 說明="")
        except Exception as e:  # noqa: BLE001
            one = dict(收斂=False, f4_pct=np.nan, τ=np.nan, 警告數=len(wl), 錯誤=str(e)[:80])
    md += ["## 單階段 MixedLM(行政區的 f4 隨機斜率；只做描述)", "",
           f"- 樣本：納入的 {len(inc)} 區，{len(sub)} 筆。沒有建物隨機截距，同棟相關沒有處理，標準誤偏小，不做檢定、不用來判讀。", "",
           md_table(pd.DataFrame([one])), "",
           "- 單階段只讓 f4 隨區變動；兩階段讓所有共變數都隨區變動，兩者的 τ 不是同一個量。", ""]

    md += ["## 固定敘述(依主要分析)", "", f"- {statement(re)}{sens_txt}", "",
           "- 報告正文不點名個別行政區；森林圖列出所有納入的區。", ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    # 森林圖
    order = inc.sort_values("b")   # 保留 inc 的索引(0..K-1),對應 re 的陣列
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(order) + 1.5))
    ax.axvspan(pct(L), pct(U), color="gray", alpha=0.15, lw=0)
    ax.axvline(0, color="gray", lw=0.8)
    ax.axvline(pct(re["mu"]), color="black", lw=1, ls="--")
    lo_r, hi_r = [pct(x) for x in order.b - 1.96 * order.s], [pct(x) for x in order.b + 1.96 * order.s]
    ax.errorbar([pct(x) for x in order.b], y - 0.15,
                xerr=[np.array([pct(x) for x in order.b]) - lo_r, np.array(hi_r) - [pct(x) for x in order.b]],
                fmt="o", ms=4, color="#257de0", capsize=2, lw=1, label="raw (95% CI)")
    eb = re["eb"][order.index.values]
    eb_se = re["eb_se"][order.index.values]
    ax.errorbar([pct(x) for x in eb], y + 0.15,
                xerr=[np.array([pct(x) for x in eb]) - [pct(x) for x in eb - 1.96 * eb_se],
                      np.array([pct(x) for x in eb + 1.96 * eb_se]) - [pct(x) for x in eb]],
                fmt="s", ms=4, color="#f47230", capsize=2, lw=1, label="shrunken (approx.)")
    ax.set_yticks(y); ax.set_yticklabels([f"D{i + 1}" for i in y])
    ax.set_xlabel("4F effect (%)"); ax.legend(loc="lower right", fontsize=8)
    ax.set_title("District-level 4F effects (gray: ±2%, dashed: μ)", fontsize=10)
    fig.tight_layout(); fig.savefig(outdir / "森林圖.png", dpi=150); plt.close(fig)
    key = order[["行政區"]].assign(圖中代號=[f"D{i + 1}" for i in y])
    (outdir / "出處.md").write_text("\n".join(["# EX07 圖片出處", "", HEADER, ""] + [f"- {x}" for x in prov] + [
        "", "- `森林圖.png`:各區原始估計(95% CI,藍)與經驗貝氏估計(近似區間，忽略 μ、τ² 的不確定性，橘)，依原始估計排序；灰帶 ±2%,虛線 μ",
        "", "圖中代號對照(只供查閱；報告正文不點名個別行政區):", "", md_table(key)]), encoding="utf-8", newline="\n")
    print(f"EX07 完成:K={re['K']}、Q p={re['p_q']:.3g}、τ={math.sqrt(re['tau2']):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "extra_analysis" / "EX07"))
    a = ap.parse_args()
    main(a.sample, Path(a.outdir))
