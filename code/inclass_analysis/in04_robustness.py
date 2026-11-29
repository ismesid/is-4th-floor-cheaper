# 依據 plan/inclass_analysis/IN04_子樣本與敏感度分析/v4.md(tag: IN04-v4-locked)
"""IN04 子樣本與敏感度分析(S1a–S7,共 10 個估計)。

用法:python code/inclass_analysis/in04_robustness.py [--sample confirm|explore] [--indir analysis/inclass_analysis] [--outdir ...]
執行順序:IN02 → IN03 → primary_hypotheses → 本程式 → primary_hypotheses。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np  # noqa: F401  (patsy 公式用 np.log)
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
import design_check  # noqa: E402
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_TERMS, prepare  # noqa: E402
from report import CLASS_LABEL, ci, classify, holm, md_table, pct, tost_p, two_sided_p  # noqa: E402

PLAN = "plan/inclass_analysis/IN04_子樣本與敏感度分析/v4.md(tag IN04-v4-locked)"
SCRIPT = "code/inclass_analysis/in04_robustness.py"
M5_NEED = ["log_price", "floor", "total_floors", "age", "area_ping", "rooms", "has_mgmt", "elevator", "btype",
           "district", "quarter"]
S3_TERMS = ["floor", "f2", "f4", "top", "C(total_floors)", "age", "I(age ** 2)", "C(district)", "np.log(area_ping)",
            "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish", "C(quarter)"]


def read_hp(p: Path) -> float:
    return float(pd.read_csv(p, comment="#").iloc[0]["estimate"])


def fit_terms(y: str, terms: list[str], d: pd.DataFrame) -> dict:
    """設計矩陣檢查後用叢集穩健標準誤估計 f4。"""
    chk = design_check.check(terms, d, "f4", eval_env=0)
    if not chk["estimable"]:
        return dict(est=np.nan, se=np.nan, dropped=chk["dropped"], note=f"無法估計:{chk['reason']}")
    r = smf.ols(f"{y} ~ " + " + ".join(chk["terms"]), data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["building_id"])[0]})
    return dict(est=float(r.params["f4"]), se=float(r.bse["f4"]), dropped=chk["dropped"], note="")


def fit_dip(d: pd.DataFrame) -> dict:
    cells = d.groupby("floor").agg(n=("log_price", "size"), b=("building_id", "nunique"))
    if not all(f in cells.index and cells.loc[f, "n"] >= 30 and cells.loc[f, "b"] >= 10 for f in (3, 4, 5)):
        return dict(est=np.nan, se=np.nan, dropped=[], note="無法估計:3/4/5 樓某格不足 30 筆或 10 棟")
    r = smf.ols("log_price ~ C(floor)", data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["building_id"])[0]})
    names = list(r.params.index)
    v = np.zeros(len(names)); v[names.index("C(floor)[T.4]")] = 1; v[names.index("C(floor)[T.5]")] = -0.5
    t = r.t_test(v)
    return dict(est=float(np.squeeze(t.effect)), se=float(np.squeeze(t.sd)), dropped=[], note="",
                cells=", ".join(f"{f} 樓 {int(cells.loc[f, 'n'])} 筆/{int(cells.loc[f, 'b'])} 棟" for f in (3, 4, 5)))


def main(sample: str, indir: Path, outdir: Path) -> None:
    for p in [indir / "IN02" / "hp1.csv", indir / "IN03" / "hp2.csv", indir / "IN03" / "cooks_outliers.csv"]:
        if not p.exists():
            raise SystemExit(f"缺少 {p}:請先依序執行 IN02、IN03(不自行重算)")
    hp1, hp2 = read_hp(indir / "IN02" / "hp1.csv"), read_hp(indir / "IN03" / "hp2.csv")
    cooks = set(pd.read_csv(indir / "IN03" / "cooks_outliers.csv", comment="#", dtype=str)["編號"])

    allrows = prepare(load_sample(sample))
    main_df = allrows[allrows["main"] == 1]
    in03 = main_df[main_df["cov_complete"] == 1].dropna(subset=M5_NEED).copy()
    in02 = main_df[main_df["floor"].isin([3, 4, 5]) & main_df["bgroup"].isin(["W5", "E7"]) & main_df["log_price"].notna()].copy()
    outdir.mkdir(parents=True, exist_ok=True)
    prov = provenance(PLAN, SCRIPT, allrows)

    res, info = {}, {}
    e7 = in02[in02["bgroup"] == "E7"]
    for k, lo, hi in [("S1a", 7, 10), ("S1b", 11, 15), ("S1c", 16, 10 ** 6)]:
        res[k] = fit_dip(e7[(e7.total_floors >= lo) & (e7.total_floors <= hi)])
    s2 = M5_TERMS + ['C(relpos_grp, Treatment("低"))', 'elevator:C(relpos_grp, Treatment("低"))']
    res["S2"] = fit_terms("log_price", s2, in03)
    w = in03[in03["bgroup"].isin(["W4", "W5"]) & in03["floor"].between(2, 5)]
    res["S3"] = fit_terms("log_price", S3_TERMS, w)
    res["S4a"] = fit_terms("log_price", M5_TERMS, in03[in03.city == "A"])
    res["S4b"] = fit_terms("log_price", M5_TERMS, in03[in03.city == "F"])

    # S5
    cand5 = allrows[(allrows.x2 == 1) & (allrows.x1 == 0) & (allrows.x3 == 0) & (allrows.x5 == 0) & (allrows.x6 == 0)]
    need5 = ["age0", "log_price", "floor", "total_floors", "area_ping", "rooms", "has_mgmt", "elevator", "btype", "district", "quarter"]
    add5 = cand5.dropna(subset=need5)
    s5 = pd.concat([in03, add5]).copy()
    s5["presale"] = s5["x2"]
    s5["age0"] = s5["age0"].astype(float)
    t5 = [t for t in M5_TERMS if t not in ("age", "I(age ** 2)")] + ["age0", "I(age0 ** 2)", "age_neg", "presale"]
    res["S5"] = fit_terms("log_price", t5, s5)
    info["S5"] = (f"x2 候選 {len(cand5)} 筆；因 age0 等缺漏排除 {len(cand5) - len(add5)} 筆；加回 {len(add5)} 筆"
                  f"(age_neg True {int((add5.age_neg == 1).sum())}、False {int((add5.age_neg == 0).sum())})")

    # S6
    c6 = allrows[(allrows.x1 == 0) & (allrows.x2 == 0) & (allrows.x4 == 0) & (allrows.x5 == 0)
                 & (allrows.price_ping_total > 0)].dropna(
        subset=["price_ping_total", "floor", "total_floors", "age", "area_ping", "rooms", "has_mgmt", "elevator", "btype", "district", "quarter"]).copy()
    c6["log_price_total"] = np.log(c6["price_ping_total"])
    keep = pd.Series(False, index=c6.index)
    for c in ("A", "F"):
        m = c6.city == c
        q1, q3 = np.percentile(c6.loc[m, "log_price_total"], [25, 75])
        iqr = q3 - q1
        keep |= m & c6["log_price_total"].between(q1 - 3 * iqr, q3 + 3 * iqr)
    s6 = c6[keep]
    res["S6"] = fit_terms("log_price_total", M5_TERMS, s6)
    info["S6"] = f"候選 {len(c6)} 筆(其中 x3 {int((c6.x3 == 1).sum())} 筆);依縣市 3·IQR 排除 {int((~keep).sum())} 筆"
    res["S7"] = fit_terms("log_price", M5_TERMS, in03[~in03["編號"].isin(cooks)])

    order = ["S1a", "S1b", "S1c", "S2", "S3", "S4a", "S4b", "S5", "S6", "S7"]
    ok = [k for k in order if not np.isnan(res[k]["est"])]
    p2 = holm([two_sided_p(res[k]["est"], res[k]["se"]) for k in ok])
    pt = holm([tost_p(res[k]["est"], res[k]["se"]) for k in ok])
    rows, n_cons = [], {"高度重疊(S5–S7)": [0, 0], "樣本不同(S1–S4)": [0, 0]}
    for k in order:
        r = res[k]
        row = {"編號": k, "刪除的項": "、".join(r["dropped"]) or "", "備註": r["note"] or r.get("cells", "")}
        if k in ok:
            i = ok.index(k)
            lo, hi = ci(r["est"], r["se"]); lo9, hi9 = ci(r["est"], r["se"], 0.9)
            ref = hp1 if k.startswith("S1") else hp2
            cons = lo <= ref <= hi
            g = "高度重疊(S5–S7)" if k in ("S5", "S6", "S7") else "樣本不同(S1–S4)"
            n_cons[g][0] += cons; n_cons[g][1] += 1
            c = classify(r["est"], p2[i], pt[i])
            row.update({"點估計": f"{pct(r['est']):.2f}%", "95% CI": f"{pct(lo):.2f}% ~ {pct(hi):.2f}%",
                        "90% CI": f"{pct(lo9):.2f}% ~ {pct(hi9):.2f}%", "雙尾 Holm 後": p2[i], "TOST Holm 後": pt[i],
                        "分類": c, "一致": "是" if cons else "否"})
            r["cls"] = c
        else:
            r["cls"] = "無法估計"
        rows.append(row)
    n_ok = len(ok)
    n_c = sum(v[0] for v in n_cons.values())
    robust = n_c >= 0.8 * n_ok if n_ok else False

    md = ["# IN04 子樣本與敏感度分析 — 結果", ""] + [f"- {x}" for x in prov] + [""]
    md += [f"- 可估計 {n_ok} 個(雙尾 m = {n_ok}、TOST m = {n_ok});對照：S1 對 H-P1 點估計 {pct(hp1):.2f}%,S2–S7 對 H-P2 點估計 {pct(hp2):.2f}%", ""]
    md += [md_table(pd.DataFrame(rows)), ""]
    md += [f"S3 分類:{res['S3']['cls']}", ""]
    md += ["## 穩健性", "",
           f"- 一致:{n_c} / {n_ok}(門檻 80%)→ **{'結論穩健' if robust else '結論不穩健'}**",
           "- " + ";".join(f"{g}:{a}/{b}" for g, (a, b) in n_cons.items()),
           "- 不可因此改變主要假設的結論；不能把某個子樣本的顯著結果當成主要結論。", ""]
    md += ["## 樣本說明", ""] + [f"- {k}:{v}" for k, v in info.items()] + [""]
    md += [f"(分類代號:{'、'.join(f'{k} {v}' for k, v in CLASS_LABEL.items())})", ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(figsize=(6, 5))
    labs = ["H-P1", "H-P2"] + order
    ests = [hp1, hp2] + [res[k]["est"] for k in order]
    ses = [np.nan, np.nan] + [res[k]["se"] for k in order]
    for i, (e, s) in enumerate(zip(ests, ses)):
        if np.isnan(e):
            continue
        if np.isnan(s):
            ax.plot(pct(e), i, "s", color="k")
        else:
            lo, hi = ci(e, s)
            ax.errorbar(pct(e), i, xerr=[[pct(e) - pct(lo)], [pct(hi) - pct(e)]], fmt="o", capsize=3)
    ax.axvline(0, color="gray", lw=0.8); ax.axvspan(-2, 2, color="gray", alpha=0.1)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.set_xlabel("4F effect (%)")
    fig.tight_layout(); fig.savefig(outdir / "森林圖.png", dpi=150); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# IN04 圖片出處", ""] + [f"- {x}" for x in prov] + [
        "", "- `森林圖.png`:H-P1、H-P2(只畫點估計)與 S1–S7 的估計值和 95% CI,灰帶為 ±2%"]), encoding="utf-8", newline="\n")
    print(f"IN04 完成({sample});可估計 {n_ok}、一致 {n_c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--indir", default=str(ROOT / "analysis" / "inclass_analysis"))
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "inclass_analysis" / "IN04"))
    a = ap.parse_args()
    main(a.sample, Path(a.indir), Path(a.outdir))
