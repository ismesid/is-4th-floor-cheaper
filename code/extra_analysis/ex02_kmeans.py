# 依據 plan/extra_analysis/EX02_kmeans分群/v4.md(tag: EX02-v4-locked)
"""EX02 k-means 分群(兩階段)。

用法:
    python code/extra_analysis/ex02_kmeans.py --stage 1 [--sample ...] [--outdir ...]   # 不讀價格：分群、選 k、命名、可估計群、m
    (commit 第一階段輸出)
    python code/extra_analysis/ex02_kmeans.py --stage 2 [--sample ...] [--outdir ...]   # 讀價格:Q5b、Q5c
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import sklearn
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
import design_check  # noqa: E402
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_TERMS, prepare  # noqa: E402
from report import CLASS_LABEL, ci, classify, holm, md_table, pct, tost_p, two_sided_p  # noqa: E402

PLAN = "plan/extra_analysis/EX02_kmeans分群/v4.md(tag EX02-v4-locked)"
SCRIPT = "code/extra_analysis/ex02_kmeans.py"
SEED = 20261120
FEAT = ["age", "ln_area", "total_floors", "elevator", "rooms", "has_mgmt"]
NEED = ["f4", "age", "district", "floor_c", "top", "f1", "f2", "total_floors", "elevator", "tower", "area_ping",
        "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish", "quarter",
        "building_id"]
PRICE_COLS = ["log_price", "price_ping", "price_ping_total"]


def sample_df(sample: str, drop_price: bool) -> pd.DataFrame:
    df = prepare(load_sample(sample, main_only=True))
    df = df[df.cov_complete == 1].dropna(subset=NEED).copy()
    if drop_price:
        df = df.drop(columns=[c for c in PRICE_COLS if c in df])
        assert not any(c in df for c in PRICE_COLS)
    df["ln_area"] = np.log(df["area_ping"])
    return df  # confirm.csv 依編號排序，篩選後保持原順序


def stage1(sample: str, outdir: Path) -> None:
    df = sample_df(sample, drop_price=True)
    X = StandardScaler().fit_transform(df[FEAT].astype(float).values)
    idx = np.random.default_rng(SEED).choice(len(df), min(20000, len(df)), replace=False)
    ks, sil, inert, labels = list(range(2, 9)), [], [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        labels[k] = km.labels_; inert.append(km.inertia_)
        sil.append(silhouette_score(X[idx], km.labels_[idx], metric="euclidean"))
    best = ks[int(np.argmax(sil))]  # argmax 取第一個最大值 = 同分取較小 k
    lab = labels[best]
    # 依平均屋齡由小到大重新編號(同分依平均總樓層由大到小)
    g = pd.DataFrame({"c": lab, "age": df.age.values, "tf": df.total_floors.values}).groupby("c").mean()
    order = g.sort_values(["age", "tf"], ascending=[True, False]).index.tolist()
    remap = {old: i + 1 for i, old in enumerate(order)}
    df["cluster"] = [remap[c] for c in lab]

    feat = df.groupby("cluster").agg(**{f"{c}_平均": (c, "mean") for c in FEAT}, **{f"{c}_標準差": (c, "std") for c in FEAT},
                                     筆數=("f4", "size"), 建物數=("building_id", "nunique"), 四樓筆數=("f4", "sum"))
    feat["名稱"] = [f"群 {j}:{'有電梯' if r['elevator_平均'] >= 0.5 else '無電梯'}・屋齡 {round(r['age_平均'])} 年・"
                    f"{round(df.loc[df.cluster == j, 'area_ping'].mean())} 坪・{round(r['total_floors_平均'])} 層"
                    for j, r in feat.iterrows()]

    # 可估計的群(第一階段，不看價格)
    est, checks, minority = [], {}, {}
    for j in sorted(df.cluster.unique()):
        d = df[df.cluster == j]
        bins = {c: int(min(d[c].sum(), len(d) - d[c].sum())) for c in
                ["f4", "top", "f1", "f2", "elevator", "tower", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish"]}
        minority[j] = bins
        if len(d) < 500 or d.f4.sum() < 30:
            checks[j] = {"estimable": False, "dropped": [], "reason": "筆數 < 500 或 4 樓 < 30"}
            continue
        c = design_check.check(M5_TERMS, d, "f4", eval_env=0)
        checks[j] = c
        if c["estimable"]:
            est.append(int(j))
    G = len(est)
    m2 = G + 1 if G >= 2 else G
    assign = df[["編號", "cluster"]].sort_values("編號")
    outdir.mkdir(parents=True, exist_ok=True); (outdir / "圖").mkdir(exist_ok=True)
    ap = outdir / "群指派.csv"
    assign.to_csv(ap, index=False, encoding="utf-8", lineterminator="\n")
    sha = hashlib.sha256(ap.read_bytes()).hexdigest()
    (outdir / "第一階段.json").write_text(json.dumps({"k": best, "estimable": est, "terms": {str(k): v.get("terms", []) for k, v in checks.items()},
                                                    "sha256": sha, "names": feat["名稱"].to_dict()}, ensure_ascii=False, indent=1), encoding="utf-8")
    cross = df.groupby("building_id").cluster.nunique()
    prov = provenance(PLAN, SCRIPT, df) + [f"scikit-learn {sklearn.__version__}、numpy {np.__version__}、OMP_NUM_THREADS=1"]
    md = ["# EX02 第一階段：分群(不讀價格)", ""] + [f"- {x}" for x in prov] + [""]
    md += ["## 各 k", "", md_table(pd.DataFrame({"k": ks, "silhouette": sil, "inertia": inert})), "",
           f"- **選定 k = {best}**(silhouette {max(sil):.3f}" + (";< 0.25,分群結構不明顯)" if max(sil) < 0.25 else ")"), ""]
    md += ["## 群特徵", "", md_table(feat.reset_index()), ""]
    md += ["## 可估計的群與設計矩陣檢查", "", md_table(pd.DataFrame([
        {"群": j, "可估計": "是" if checks[j]["estimable"] else "否", "刪掉的 term": "、".join(checks[j].get("dropped", [])),
         "原因": checks[j].get("reason", ""), "二元變數少數類筆數": json.dumps(minority[j], ensure_ascii=False)} for j in checks])), "",
           f"- 可估計群數 G = {G};**Q5c 族:雙尾 m = {m2}、TOST m = {G}**" + (";G = 0,Q5c 不做檢定" if G == 0 else ""),
           f"- 同一棟分到不同群：{int((cross > 1).sum())} 棟、{int(df.building_id.isin(cross[cross > 1].index).sum())} 筆",
           f"- `群指派.csv` SHA-256:`{sha}`", ""]
    (outdir / "分群.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(ks, inert, marker="o"); ax[0].set_title("elbow (inertia)")
    ax[1].plot(ks, sil, marker="o"); ax[1].set_title("silhouette")
    fig.tight_layout(); fig.savefig(outdir / "圖" / "選k.png", dpi=150); plt.close(fig)
    print(f"EX02 第一階段完成:k = {best},可估計群 {est}")


def stage2(sample: str, outdir: Path) -> None:
    info = json.loads((outdir / "第一階段.json").read_text(encoding="utf-8"))
    ap = outdir / "群指派.csv"
    assert hashlib.sha256(ap.read_bytes()).hexdigest() == info["sha256"], "群指派.csv 的 SHA-256 不一致，停止"
    df = sample_df(sample, drop_price=False)
    asg = pd.read_csv(ap, dtype={"編號": str})
    df = df.merge(asg, on="編號", how="inner", validate="1:1")
    df.attrs["sample"] = sample
    df["_g"] = pd.factorize(df.building_id)[0]
    prov = provenance(PLAN, SCRIPT, df)

    # Q5b
    r = smf.ols("log_price ~ C(cluster)", data=df).fit(cov_type="cluster", cov_kwds={"groups": df._g})
    cl_terms = [t for t in r.params.index if t.startswith("C(cluster)")]
    w = r.wald_test(", ".join(f"{t} = 0" for t in cl_terms), use_f=False, scalar=True)
    eff = [{"群": t, "相對群 1": f"{pct(r.params[t]):.2f}%", "95% CI": "{:.2f}% ~ {:.2f}%".format(*[pct(x) for x in ci(r.params[t], r.bse[t])])}
           for t in cl_terms]
    classic_f = smf.ols("log_price ~ C(cluster)", data=df).fit()
    bl = df.sort_values("編號").groupby("building_id").agg(
        cluster=("cluster", lambda s: s.value_counts().sort_index().idxmax()), district=("district", "first"))
    tab0 = pd.crosstab(bl.cluster, bl.district)
    tab = tab0.copy()
    while True:
        chi, pchi, dof, expct = stats.chi2_contingency(tab, correction=False)
        if (expct < 5).mean() <= 0.2 or tab.shape[1] <= 2:
            break
        cols = [c for c in tab.columns if c != "其他"]
        sizes = tab[cols].sum().sort_values(kind="mergesort")
        smallest = sorted(sizes[sizes == sizes.iloc[0]].index)[0]
        tab["其他"] = tab.get("其他", 0) + tab[smallest]
        tab = tab.drop(columns=smallest)
        if len([c for c in tab.columns if c != "其他"]) <= 1:
            chi, pchi, dof, expct = stats.chi2_contingency(tab, correction=False)
            break
    cramer = float(np.sqrt(chi / (tab.values.sum() * (min(tab.shape) - 1))))
    q5b_h = holm([float(w.pvalue), float(pchi)])

    # Q5c:區塊對角聯合模型
    est = info["estimable"]
    G = len(est)
    q5c_rows, eq_text, eq_p = [], "", None
    if G >= 1:
        blocks, cols = [], []
        sub = df[df.cluster.isin(est)].copy()
        for j in est:
            d = sub[sub.cluster == j]
            Xj = patsy.dmatrix("1 + " + " + ".join(info["terms"][str(j)]), d, return_type="dataframe", eval_env=0)
            Xj.columns = [f"g{j}:{c}" for c in Xj.columns]
            blocks.append(Xj)
        X = pd.concat(blocks, axis=0).fillna(0.0).loc[sub.index]
        assert np.linalg.matrix_rank(X.values) == X.shape[1], "聯合模型秩不足"
        jm = sm.OLS(sub.log_price.values, X.values).fit(cov_type="cluster", cov_kwds={"groups": sub._g.values})
        names = list(X.columns)
        b = {j: (float(jm.params[names.index(f"g{j}:f4")]), float(jm.bse[names.index(f"g{j}:f4")])) for j in est}
        if G >= 2:
            R = np.zeros((G - 1, len(names)))
            for i, j in enumerate(est[1:]):
                R[i, names.index(f"g{j}:f4")] = 1; R[i, names.index(f"g{est[0]}:f4")] = -1
            wt = jm.wald_test(R, use_f=False, scalar=True)
            eq_p = float(wt.pvalue)
        pvals = [two_sided_p(*b[j]) for j in est] + ([eq_p] if G >= 2 else [])
        ph = holm(pvals)
        th = holm([tost_p(*b[j]) for j in est])
        for i, j in enumerate(est):
            e, s = b[j]; lo, hi = ci(e, s)
            c = classify(e, ph[i], th[i])
            q5c_rows.append({"群": info["names"][str(j)], "筆數": int((sub.cluster == j).sum()), "f4": f"{pct(e):.2f}%",
                             "95% CI": f"{pct(lo):.2f}% ~ {pct(hi):.2f}%", "Holm 後 p": ph[i], "TOST Holm 後": th[i],
                             "分類": f"{c} {CLASS_LABEL[c]}"})
        sil_low = "silhouette < 0.25" in (outdir / "分群.md").read_text(encoding="utf-8") or "分群結構不明顯" in (outdir / "分群.md").read_text(encoding="utf-8")
        if G < 2:
            eq_text = "可估計的群少於 2 群，無法檢定 4 樓效果在各群是否相同。"
        elif ph[-1] >= 0.05:
            eq_text = "沒有證據顯示 4 樓效果在各群不同。"
        elif not sil_low:
            eq_text = "4 樓效果在各群不同。"
        else:
            eq_text = "4 樓效果在各群不同，但分群結構不明顯，這個差異不解讀為不同市場的定價邏輯，只表示 4 樓效果和房屋條件有關。"
    else:
        eq_text = "沒有可估計的群。"

    md = ["# EX02 第二階段：價格分析", ""] + [f"- {x}" for x in prov] + [f"- `群指派.csv` SHA-256 比對通過", ""]
    md += ["## Q5b(一族：雙尾 m = 2、TOST m = 0)", "",
           f"- 價格差異 Wald χ²({len(cl_terms)} df)= {float(np.squeeze(w.statistic)):.2f},p = {float(w.pvalue):.4g},Holm 後 {q5b_h[0]:.4g}",
           f"- 群 × 行政區卡方(建物層級)= {chi:.2f},自由度 {dof},p = {pchi:.4g},Holm 後 {q5b_h[1]:.4g};Cramér's V = {cramer:.3f}",
           f"- 古典單因子 ANOVA(只做呈現):F = {classic_f.fvalue:.2f},p = {classic_f.f_pvalue:.3g}", "",
           md_table(pd.DataFrame(eff)), "", "### 卡方列聯表(合併前)", "", md_table(tab0, index=True), "",
           "### 卡方列聯表(合併後)", "", md_table(tab, index=True), ""]
    md += [f"## Q5c(雙尾 m = {G + 1 if G >= 2 else G}、TOST m = {G})", "", md_table(pd.DataFrame(q5c_rows)) if q5c_rows else "(無)", "",
           f"- 相等檢定 p = {eq_p if eq_p is not None else '不適用'}" + (f",Holm 後 {ph[-1]:.4g}" if G >= 2 else ""),
           f"- **判讀**:「{eq_text}」", "- 只能說「在某一群中 4 樓效果的分類是……」,不能取代 H-P1、H-P2 的結論。", ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    if q5c_rows:
        fig, ax = plt.subplots(figsize=(6, 0.6 * G + 1.5))
        for i, j in enumerate(est):
            e, s = b[j]; lo, hi = ci(e, s)
            ax.errorbar(pct(e), i, xerr=[[pct(e) - pct(lo)], [pct(hi) - pct(e)]], fmt="o", capsize=3)
        ax.set_yticks(range(G)); ax.set_yticklabels([f"cluster {j}" for j in est]); ax.axvline(0, color="gray", lw=0.8)
        ax.axvspan(-2, 2, color="gray", alpha=0.1); ax.set_xlabel("4F effect (%)"); fig.tight_layout()
        fig.savefig(outdir / "圖" / "各群f4.png", dpi=150); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# EX02 圖片出處", ""] + [f"- {x}" for x in prov] + [
        "", "- `圖/選k.png`:各 k 的 inertia 與 silhouette(第一階段)", "- `圖/各群f4.png`:各群 f4 與 95% CI(第二階段)"]),
        encoding="utf-8", newline="\n")
    print(f"EX02 第二階段完成({sample})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2])
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "extra_analysis" / "EX02"))
    a = ap.parse_args()
    (stage1 if a.stage == 1 else stage2)(a.sample, Path(a.outdir))
