# 依據 plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag: EX05-v3-locked)第 3、4、6、7 節
"""EX05 位置特徵與分析(事後探索)。

Q6b:M5 加入到捷運站的距離後，4 樓係數的變化(只做描述)。
Q6:讀取 ex05_q6.py 在 GPU 上產生的各折 MAPE(data/processed/EX05/q6_folds.csv),做檢定並寫進結果。

用法:python code/extra_analysis/ex05_location.py [--outdir 路徑] [--no-git-check]
    --no-git-check 只供假資料測試：跳過「比對等級對照.md、mrt_open_dates.csv 已 commit」的檢查。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
from load import load_sample, provenance  # noqa: E402
from m5_spec import F4, formula, prepare  # noqa: E402
from report import ci, md_table, pct  # noqa: E402

PLAN = "plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag EX05-v3-locked)"
SCRIPT = "code/extra_analysis/ex05_location.py"
EX = ROOT / "analysis" / "extra_analysis" / "EX05"
PRE_PRICE = [EX / "比對等級對照.md", EX / "mrt_open_dates.csv"]
M5_VARS = ["log_price", "f4", "age", "district", "floor_c", "top", "f1", "f2", "total_floors", "elevator",
           "tower", "area_ping", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext",
           "has_furnish", "quarter", "building_id"]
HEADER = "**事後探索，不能當確認性結論**"


def check_committed() -> None:
    """v3 第 3 節：等級對照與啟用日期清單要在合併任何價格資料之前 commit。"""
    for p in PRE_PRICE:
        rel = p.relative_to(ROOT).as_posix()
        assert p.exists(), f"{rel} 不存在，停止"
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", rel], capture_output=True)
        assert tracked.returncode == 0, f"{rel} 尚未 commit,停止"
        dirty = subprocess.run(["git", "-C", str(ROOT), "diff", "HEAD", "--quiet", "--", rel])
        assert dirty.returncode == 0, f"{rel} 有未 commit 的修改，停止"


def location_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """建物座標(比對成功者)+ 到最近捷運站點位的距離。"""
    geo = pd.read_csv(ROOT / "data" / "processed" / "geocode.csv", dtype={"building_id": str})
    st = pd.read_csv(ROOT / "data" / "processed" / "mrt_stations.csv", dtype=str)
    st[["x", "y"]] = st[["x", "y"]].astype(float)
    assert (st.open_date <= "2026-09-30").all()
    g = geo[geo.success.astype(str) == "True"].copy()
    d, _ = cKDTree(st[["x", "y"]].values).query(g[["x", "y"]].values, k=1)
    g["dist_mrt"] = d
    g["ln_dist_mrt"] = np.log(g["dist_mrt"] + 50)
    g["loc_group"] = [f"{int(a // 200)}_{int(b // 200)}" for a, b in zip(g.x, g.y)]
    return geo, g[["building_id", "x", "y", "dist_mrt", "ln_dist_mrt", "loc_group"]]


def success_rates(geo: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """比對成功率：全部上傳建物，分縣市、分 bgroup(建物的 bgroup 取兩個樣本中出現最多者)。"""
    ids = pd.concat([pd.read_csv(ROOT / "data" / "processed" / f"{s}.csv", usecols=["building_id", "city", "bgroup"],
                                 dtype=str, keep_default_na=False) for s in ("confirm", "explore")])
    b = ids.groupby("building_id").agg(city=("city", "first"), bgroup=("bgroup", lambda s: s.mode().iloc[0]))
    m = b.join(geo.set_index("building_id")[["success"]], how="left")
    m["success"] = m["success"].astype(str) == "True"
    by_city = m.groupby("city").success.agg(建物數="size", 成功="sum", 成功率="mean").reset_index()
    by_city["city"] = by_city.city.map({"A": "臺北市", "F": "新北市"})
    by_bg = m.groupby("bgroup").success.agg(建物數="size", 成功="sum", 成功率="mean").reset_index()
    return by_city, by_bg, float(m.success.mean())


def fitc(f, d):
    return smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["_g"]})


def q6b(feat: pd.DataFrame) -> tuple[list[str], pd.DataFrame, dict]:
    raw = load_sample("confirm", main_only=True)
    df = prepare(raw)
    df = df[df["cov_complete"] == 1].dropna(subset=M5_VARS).copy()
    n_all, b_all = len(df), df.building_id.nunique()
    s = df.merge(feat, on="building_id", how="inner")
    s.attrs["sample"] = "confirm"
    s["_g"] = pd.factorize(s["building_id"])[0]
    rows = []
    fits = {}
    for name, f in [("M5", formula("M5")), ("M5 + ln_dist_mrt", formula("M5", add=["ln_dist_mrt"]))]:
        r = fitc(f, s)
        X = r.model.exog
        assert np.linalg.matrix_rank(X) == X.shape[1], f"{name} 設計矩陣秩不足，停止"
        b, se = float(r.params[F4]), float(r.bse[F4])
        lo, hi = ci(b, se)
        rows.append({"模型": name, "f4_pct": pct(b), "CI下": pct(lo), "CI上": pct(hi), "筆數": int(r.nobs)})
        fits[name] = r
    tab = pd.DataFrame(rows)
    info = {"n_all": n_all, "b_all": b_all, "n": len(s), "b": s.building_id.nunique(),
            "share_rows": len(s) / n_all, "share_b": s.building_id.nunique() / b_all, "sample": s}
    r2 = fits["M5 + ln_dist_mrt"]
    bd, sd = float(r2.params["ln_dist_mrt"]), float(r2.bse["ln_dist_mrt"])
    info["dist_coef"] = (bd, *ci(bd, sd))
    return provenance(PLAN, SCRIPT, s), tab, info


Q6_FOLDS = ROOT / "data" / "processed" / "EX05" / "q6_folds.csv"
Q6_GROUP = {"loc": "主要結果(200 公尺方格分組)", "bld": "敏感度(建物分組，同 EX01)"}


def q6_report(outdir: Path) -> list[str]:
    """v3 第 6 節 Q6 第 4、5 點：各方法「有位置 − 沒有位置」10 折 MAPE 差，Nadeau–Bengio 修正成對 t 檢定、Holm(m = 3)、95% CI。
    各折 MAPE 由 code/extra_analysis/ex05_q6.py run 在 GPU 上產生。"""
    import math
    from scipy import stats
    from report import holm
    if not Q6_FOLDS.exists():
        return ["## Q6:加入位置特徵後的估價誤差", "", "- 尚未執行(`data/processed/EX05/q6_folds.csv` 不存在)。", ""]
    env = [ln[2:] for ln in Q6_FOLDS.read_text(encoding="utf-8").splitlines() if ln.startswith("# ")]
    F = pd.read_csv(Q6_FOLDS, comment="#")
    assert len(F) == 120, f"q6_folds.csv 應有 120 列(2 分組 × 2 版本 × 3 方法 × 10 折),實際 {len(F)}"
    md = ["## Q6:加入位置特徵後的估價誤差", "",
          "- 各折 MAPE 由 `code/extra_analysis/ex05_q6.py run` 產生；RF、kNN 以 cuML(GPU)執行，數字不會和 EX01 的 sklearn 結果完全相同。"
          "同一分組下，有 / 沒有位置特徵兩個版本用同一套實作與同一份切分。"] + [f"- {x}" for x in env] + [""]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (g, gname) in zip(axes, Q6_GROUP.items()):
        sub = F[F.grouping == g]
        tests = []
        for meth in ("迴歸", "RF", "kNN"):
            a = sub[(sub.method == meth) & (sub.version == "base")].sort_values("fold")
            b = sub[(sub.method == meth) & (sub.version == "loc")].sort_values("fold")
            d = b.MAPE.values - a.MAPE.values
            rho = float(np.mean(a.n_test.values / a.n_train.values))
            se = math.sqrt((1 / len(d) + rho) * d.var(ddof=1))
            t = d.mean() / se
            p = float(2 * stats.t.sf(abs(t), len(d) - 1))
            q = stats.t.ppf(0.975, len(d) - 1)
            tests.append({"方法": meth, "MAPE 沒有位置": a.MAPE.mean(), "MAPE 有位置": b.MAPE.mean(), "差(有−沒有)": d.mean(),
                          "95% CI 下": d.mean() - q * se, "95% CI 上": d.mean() + q * se, "t": t, "p": p})
            ax.plot(a.fold, a.MAPE, marker="o", ls="--", label=f"{ {'迴歸': 'Regression'}.get(meth, meth)} base")
            ax.plot(b.fold, b.MAPE, marker="o", label=f"{ {'迴歸': 'Regression'}.get(meth, meth)} + location")
        for x, h in zip(tests, holm([x["p"] for x in tests])):
            x["Holm 後"] = h
        ax.set_title({"loc": "200 m grid groups (main)", "bld": "building groups (sensitivity)"}[g])
        ax.set_xlabel("fold")
        md += [f"### {gname}", "", md_table(pd.DataFrame(tests)), "",
               "- 各折 RF 選出的超參數(沒有 / 有位置):" + "、".join(sub[(sub.method == "RF") & (sub.version == "base")].sort_values("fold").params)
               + " / " + "、".join(sub[(sub.method == "RF") & (sub.version == "loc")].sort_values("fold").params), ""]
    axes[0].set_ylabel("MAPE"); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(outdir / "圖" / "Q6各折MAPE.png", dpi=150); plt.close(fig)
    md += ["- 結論以主要結果(200 公尺方格分組)為準；這是事後探索，不改變第四章選出的估價器。", ""]
    return md


def main(outdir: Path, git_check: bool) -> None:
    if git_check:
        check_committed()
    geo, feat = location_features()
    by_city, by_bg, rate = success_rates(geo)
    prov, tab, info = q6b(feat)
    hp2 = ROOT / "analysis" / "inclass_analysis" / "IN03" / "hp2.csv"
    hp2_pct = pct(float(pd.read_csv(hp2, comment="#").estimate.iloc[0])) if hp2.exists() else 0.43
    a, b = tab.f4_pct.iloc[0], tab.f4_pct.iloc[1]
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "圖").mkdir(exist_ok=True)

    md = ["# EX05 經緯度與捷運距離 — 結果", "", HEADER, ""] + [f"- {x}" for x in prov] + [""]
    md += ["## 比對成功率(全部上傳建物)", "", f"- 整體成功率 {rate:.1%}", "", md_table(by_city), "", md_table(by_bg), ""]
    if rate < 0.8:
        md += [f"- 位置特徵只涵蓋 {rate:.1%} 的建物，結果可能不代表全部樣本。", ""]
    md += ["## 捷運站資料來源", ""]
    log = ROOT / "data" / "processed" / "EX05" / "tdx" / "下載紀錄.csv"
    if log.exists():
        md += [md_table(pd.read_csv(log)), ""]
    st = pd.read_csv(ROOT / "data" / "processed" / "mrt_stations.csv", dtype=str)
    md += [f"- 納入的車站點位 {len(st)} 個(115/09/30 以前啟用)", "", md_table(st.groupby("line").size().rename("點位數").reset_index()), ""]
    md += ["## Q6b:M5 加入到捷運站的距離(只做描述)", "",
           f"- 樣本：確認樣本 M5 樣本 {info['n_all']} 筆 / {info['b_all']} 棟中，建物比對成功的 {info['n']} 筆 / {info['b']} 棟"
           f"(筆數 {info['share_rows']:.1%}、建物 {info['share_b']:.1%});叢集穩健標準誤(建物)", "",
           md_table(tab), "",
           f"- 在比對成功的樣本中，加入到捷運站的距離後，4 樓係數由 {a:.2f}% 變為 {b:.2f}%(變化 {b - a:.2f} 個百分點；"
           f"全樣本的 H-P2 為 {hp2_pct:+.2f}%)。這是事後探索，不改變 H-P2 的結論。", "",
           f"- 只做呈現(計畫未列，不做判讀):`ln_dist_mrt` 係數 {info['dist_coef'][0]:.4f}"
           f"(95% CI {info['dist_coef'][1]:.4f} ~ {info['dist_coef'][2]:.4f},log 尺度)", ""]
    q = info["sample"].drop_duplicates("building_id").dist_mrt
    md += ["## 建物到最近捷運站的距離(Q6b 樣本，建物層級)", "",
           md_table(q.describe(percentiles=[.1, .25, .5, .75, .9]).rename("公尺").reset_index()), ""]
    md += q6_report(outdir)
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(np.clip(q, 0, 5000), bins=50)
    ax.set_xlabel("distance to nearest MRT station (m, clipped at 5000)"); ax.set_ylabel("buildings")
    fig.tight_layout(); fig.savefig(outdir / "圖" / "捷運距離分布.png", dpi=150); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# EX05 圖片出處", "", HEADER, ""] + [f"- {x}" for x in prov] + [
        "", "- `圖/捷運距離分布.png`:Q6b 樣本中建物到最近捷運站點位的直線距離(5,000 公尺以上併入最右側)"]
        + (["- `圖/Q6各折MAPE.png`:Q6 各方法有 / 沒有位置特徵的各折 MAPE(各折 MAPE 由 ex05_q6.py 在 GPU 上產生)"]
           if Q6_FOLDS.exists() else [])),
        encoding="utf-8", newline="\n")
    print(f"EX05 Q6b 完成:4 樓 {a:.2f}% → {b:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(EX))
    ap.add_argument("--no-git-check", action="store_true")
    a = ap.parse_args()
    main(Path(a.outdir), not a.no_git_check)
