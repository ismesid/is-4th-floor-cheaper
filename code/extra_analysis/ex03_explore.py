# 依據 plan/extra_analysis/EX03_探索性樓層輪廓/v4.md(tag: EX03-v4-locked)第 6 節第 1–4、6 項
"""EX03 探索：樓層價格輪廓與分組方式(只用探索樣本)。

用法:python code/extra_analysis/ex03_explore.py
輸出 analysis/extra_analysis/EX03/探索/:圖、表(分組嘗試)。觀察與探索衍生計畫清單另寫在 筆記.md(人工撰寫的探索筆記)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
from load import load_sample, provenance  # noqa: E402
from report import md_table  # noqa: E402

PLAN = "plan/extra_analysis/EX03_探索性樓層輪廓/v4.md(tag EX03-v4-locked)"
SCRIPT = "code/extra_analysis/ex03_explore.py"
OUT = ROOT / "analysis" / "extra_analysis" / "EX03" / "探索"
CITY = {"A": "Taipei", "F": "New Taipei"}


def group_means(d: pd.DataFrame, key: str) -> pd.DataFrame:
    """各組 log_price 平均與叢集穩健 95% CI;筆數 < 30 或建物數 < 20 不給點估計。"""
    rows = []
    for g, s in d.groupby(key):
        n, b = len(s), s.building_id.nunique()
        if n < 30 or b < 20:
            rows.append(dict(組=g, 筆數=n, 建物數=b, 平均=np.nan, 下=np.nan, 上=np.nan)); continue
        r = smf.ols("log_price ~ 1", data=s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.building_id)[0]})
        m, se = float(r.params.iloc[0]), float(r.bse.iloc[0])
        rows.append(dict(組=g, 筆數=n, 建物數=b, 平均=m, 下=m - 1.96 * se, 上=m + 1.96 * se))
    return pd.DataFrame(rows)


def plot(tabs: dict, title: str, fname: str, xlab: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, (city, lines) in zip(axes, tabs.items()):
        for lab, t in lines.items():
            t = t.dropna(subset=["平均"])
            if len(t):
                ax.errorbar(t["組"].astype(str), t["平均"], yerr=[t["平均"] - t["下"], t["上"] - t["平均"]],
                            marker="o", capsize=2, label=lab)
        ax.set_title(f"{CITY[city]} — {title}"); ax.set_xlabel(xlab); ax.set_ylabel("mean log price (95% CI)")
        ax.tick_params(axis="x", rotation=60, labelsize=7); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=150); plt.close(fig)


def main() -> None:
    df = load_sample("explore", main_only=True)
    assert (df["split"] == "explore").all()
    for c in ["floor", "total_floors"]:
        df[c] = df[c].astype(int)
    df = df[df.log_price.notna()].copy()
    df["樓層組"] = np.where(df.floor >= 21, "21+", df.floor.astype(str).str.zfill(2))
    df["relpos10"] = (10 * df.floor + df.total_floors - 1) // df.total_floors   # 整數比較：(0,0.1]→1 … (0.9,1]→10
    OUT.mkdir(parents=True, exist_ok=True)
    prov = provenance(PLAN, SCRIPT, df) + ["**探索樣本，不能當結論**"]
    figs, tables = [], []

    # 1. 樓層輪廓(依 bgroup)
    tabs = {c: {g: group_means(df[(df.city == c) & (df.bgroup == g)], "樓層組") for g in ("W4", "W5", "E7")} for c in ("A", "F")}
    plot(tabs, "floor profile by bgroup", "1_樓層輪廓.png", "floor"); figs.append(("1_樓層輪廓.png", "各樓層 log 單價平均(叢集穩健 95% CI),依縣市、bgroup"))
    for c, d in tabs.items():
        for g, t in d.items():
            tables.append((f"1. 樓層輪廓 {c} {g}", t))
    # 2. 相對位置
    tabs = {c: {g: group_means(df[(df.city == c) & (df.bgroup == g)], "relpos10") for g in ("W4", "W5", "E7")} for c in ("A", "F")}
    plot(tabs, "relative position (deciles)", "2_相對位置.png", "relpos decile"); figs.append(("2_相對位置.png", "relpos 十等分的 log 單價平均"))
    # 3. E7 依總樓層
    e7 = df[df.bgroup == "E7"].copy()
    e7["高度"] = pd.cut(e7.total_floors, [6, 12, 20, 999], labels=["7–12F", "13–20F", "21F+"])
    tabs = {c: {str(h): group_means(e7[(e7.city == c) & (e7["高度"] == h)], "樓層組") for h in ("7–12F", "13–20F", "21F+")} for c in ("A", "F")}
    plot(tabs, "E7 by building height", "3_E7依總樓層.png", "floor"); figs.append(("3_E7依總樓層.png", "E7 依總樓層 7–12、13–20、21 以上分組的樓層輪廓"))
    # 6. 排除預試建物(可選)
    nop = df[df.split_reason != "pretest"]
    tabs = {c: {g: group_means(nop[(nop.city == c) & (nop.bgroup == g)], "樓層組") for g in ("W4", "W5", "E7")} for c in ("A", "F")}
    plot(tabs, "floor profile (excl. pretest buildings)", "6_排除預試建物.png", "floor"); figs.append(("6_排除預試建物.png", "同第 1 張，排除預試建物"))

    # 4. 分組嘗試(依縣市)
    tries = []
    for c in ("A", "F"):
        d = df[df.city == c].copy()
        d["絕對"] = np.select([d.floor <= 3, d.floor <= 6], ["1–3", "4–6"], "7+")
        d["相對"] = d.relpos_grp
        prof = d.groupby("floor").log_price.mean().sort_index()
        grp, cur, start = {}, 0, prof.index[0]
        members = [start]
        for f in prof.index[1:]:
            if abs(prof[f] - prof[members].mean()) < np.log(1.02):
                members.append(f)
            else:
                for m in members:
                    grp[m] = cur
                cur += 1; members = [f]
        for m in members:
            grp[m] = cur
        d["相鄰合併"] = d.floor.map(grp).astype(str)
        for name in ("絕對", "相對", "相鄰合併"):
            r = smf.ols(f"log_price ~ C({name})", data=d).fit()
            tries.append(dict(縣市=c, 分組=name, 組數=d[name].nunique(), 殘差標準差=float(np.sqrt(r.mse_resid)), R2=float(r.rsquared)))
        tries.append(dict(縣市=c, 分組="相鄰合併的分組內容", 組數="", 殘差標準差="", R2=str(pd.Series(grp).groupby(lambda x: grp[x]).apply(lambda s: f"{s.index.min()}–{s.index.max()}").tolist())))

    md = ["# EX03 探索結果(表)", ""] + [f"- {x}" for x in prov] + [""]
    md += ["## 4. 分組嘗試(在 main 的探索樣本上，依縣市;相鄰合併用同一份資料決定分組又計算指標，有樣本內過度配適)", "", md_table(pd.DataFrame(tries)), ""]
    for t, tab in tables:
        md += [f"## {t}", "", md_table(tab), ""]
    (OUT / "表.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (OUT / "出處.md").write_text("\n".join(["# EX03 圖片出處", ""] + [f"- {x}" for x in prov] + [""] + [f"- `{f}`:{d}" for f, d in figs]),
                                 encoding="utf-8", newline="\n")
    print("EX03 探索完成")


if __name__ == "__main__":
    main()
