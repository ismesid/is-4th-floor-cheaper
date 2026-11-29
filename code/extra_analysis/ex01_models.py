# 依據 plan/extra_analysis/EX01_估價模型/v6.md(tag: EX01-v6-locked)
"""EX01 估價模型：迴歸(M5)、Random Forest、kNN 的 10 折 GroupKFold 比較。

用法:python code/extra_analysis/ex01_models.py [--sample confirm|explore] [--outdir 路徑]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_CATEGORICAL, M5_FORMULA, M5_NUMERIC, numeric_design, prepare  # noqa: E402
from report import holm, md_table  # noqa: E402

PLAN = "plan/extra_analysis/EX01_估價模型/v6.md(tag EX01-v6-locked)"
SCRIPT = "code/extra_analysis/ex01_models.py"
SEED = 20261120
CONT = ["floor", "total_floors", "relpos", "age", "ln_area", "rooms"]
BIN = ["top", "f1", "f2", "f4", "elevator", "tower", "has_mgmt", "has_park", "has_roof_ext", "has_mezz",
       "has_other_ext", "has_furnish"]
CAT = ["district", "quarter"]
RF_GRID = [(leaf, mf) for leaf in (1, 5, 10, 20) for mf in (0.33, "sqrt")]   # 編號 0–7
RF_REDUCED = [RF_GRID[i] for i in (2, 3, 6, 7)]
KNN_GRID = [5, 10, 20, 40, 80]
NEED = ["log_price", "price_ping", "f4", "age", "district", "floor", "total_floors", "top", "f1", "f2", "elevator",
        "tower", "area_ping", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext",
        "has_furnish", "quarter", "relpos", "building_id"]


def mape(y_price, pred_log):
    return float(np.mean(np.abs(np.exp(pred_log) - y_price) / y_price))


def _m5_numeric(d):
    return numeric_design(d).values


def make_reg():
    num = FunctionTransformer(_m5_numeric, validate=False)
    ct = ColumnTransformer([("num", num, NUM_INPUT),
                            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), M5_CATEGORICAL)])
    return Pipeline([("ct", ct), ("lr", LinearRegression())])


NUM_INPUT = ["f4", "age", "floor_c", "top", "f1", "f2", "total_floors", "elevator", "tower", "rooms", "has_mgmt",
             "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish", "area_ping"]


def make_rf(leaf, mf, n_jobs):
    ct = ColumnTransformer([("pass", "passthrough", CONT + BIN), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("ct", ct), ("rf", RandomForestRegressor(n_estimators=500, min_samples_leaf=leaf, max_features=mf,
                                                              random_state=SEED, n_jobs=n_jobs))])


def make_knn(k):
    ct = ColumnTransformer([("cont", StandardScaler(), CONT), ("bin", "passthrough", BIN),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("ct", ct), ("knn", KNeighborsRegressor(n_neighbors=k, weights="uniform"))])


def inner_select(make, grid, X, y_log, y_price, groups):
    """內層 3 折 GroupKFold,MAPE 最小者；同分取較前者。"""
    gkf = GroupKFold(n_splits=3)
    scores = []
    for params in grid:
        s = []
        for tr, te in gkf.split(X, y_log, groups):
            m = make(*params) if isinstance(params, tuple) else make(params)
            m.fit(X.iloc[tr], y_log[tr])
            s.append(mape(y_price[te], m.predict(X.iloc[te])))
        scores.append(np.mean(s))
    return grid[int(np.argmin(scores))]


def nb_ttest(d, rho):
    d = np.asarray(d)
    t = d.mean() / math.sqrt((1 / len(d) + rho) * d.var(ddof=1))
    return t, float(2 * stats.t.sf(abs(t), len(d) - 1))


def readme_ex03_done() -> str | None:
    s = (ROOT / "plan" / "README.md").read_text(encoding="utf-8")
    m = re.search(r"\| EX03 執行完成日期 \| ([^|]+) \|", s)
    v = m.group(1).strip() if m else ""
    return v if re.match(r"\d{4}-\d{2}-\d{2}", v) else None


def decide_grid(sample: str, n_c: int, outdir: Path) -> tuple[list, dict]:
    if sample == "explore":
        return RF_GRID, {"說明": "explore(試跑):一律完整 8 組，不讀試跑紀錄"}
    prev = outdir / "格點決定.json"
    if prev.exists():
        d = json.loads(prev.read_text(encoding="utf-8"))
        return (RF_GRID if d["格點"] == "完整 8 組" else RF_REDUCED), {**d, "說明": "沿用確認樣本第一次執行時的決定"}
    done = readme_ex03_done()
    if done is None:
        raise SystemExit("README 尚未記錄 EX03 執行完成日期，停止")
    log = ROOT / "analysis" / "extra_analysis" / "EX03" / "探索" / "試跑紀錄.md"
    rows = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith("EX01 |"):
                kv = dict(re.findall(r"(\S+?)=([^|]*)", line))
                kv = {k.strip(): v.strip() for k, v in kv.items()}
                if kv.get("日期", "9999") <= done + " 99:99":
                    rows.append(kv)
    info = {"EX03 完成日期": done, "n_c": n_c}
    if rows and rows[-1].get("狀態") == "跑完":
        try:
            te, ne = float(rows[-1]["T_e"]), float(rows[-1]["n_e"])
            tc = te * (n_c / ne) * (math.log(n_c) / math.log(ne))
            info.update({"T_e": te, "n_e": ne, "T_c": tc})
            grid = RF_REDUCED if tc > 1800 else RF_GRID
        except (KeyError, ValueError):
            grid = RF_REDUCED; info["原因"] = "T_e/n_e 無法解析"
    else:
        grid = RF_REDUCED; info["原因"] = "最後一次 EX01 試跑不是「跑完」或沒有紀錄"
    info["格點"] = "完整 8 組" if grid == RF_GRID else "縮小 4 組"
    prev.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return grid, info


def pdp(model, df, k_range, base_mask):
    out = []
    for k in k_range:
        sub = df[base_mask & (df.total_floors >= k)].copy()
        if len(sub) == 0:
            out.append((k, np.nan, 0)); continue
        sub["floor"] = k; sub["relpos"] = k / sub.total_floors
        sub["f1"] = int(k == 1); sub["f2"] = int(k == 2); sub["f4"] = int(k == 4)
        sub["top"] = (sub.total_floors == k).astype(int)
        out.append((k, float(np.mean(np.exp(model.predict(sub)))), len(sub)))
    return out


def d_pdp(model, sub):
    vals = {}
    for k in (3, 4, 5):
        s = sub.copy(); s["floor"] = k; s["relpos"] = k / s.total_floors
        s["f1"] = 0; s["f2"] = 0; s["f4"] = int(k == 4); s["top"] = (s.total_floors == k).astype(int)
        vals[k] = math.log(np.mean(np.exp(model.predict(s))))
    return vals[4] - (vals[3] + vals[5]) / 2


def main(sample: str, outdir: Path) -> None:
    os.environ.setdefault("PYTHONHASHSEED", "0")
    df = prepare(load_sample(sample, main_only=True))
    df = df[df.cov_complete == 1].dropna(subset=NEED).copy()
    df["ln_area"] = np.log(df["area_ping"])
    df = df.sort_values(["building_id", "編號"], kind="mergesort").reset_index(drop=True)
    outdir.mkdir(parents=True, exist_ok=True); (outdir / "圖").mkdir(exist_ok=True)
    prov = provenance(PLAN, SCRIPT, df) + [f"scikit-learn {sklearn.__version__}"]
    y_log, y_price, groups = df["log_price"].values, df["price_ping"].values, df["building_id"].values
    n_jobs, cpu = -1, os.cpu_count()

    # 迴歸實作檢查:預測值和 statsmodels M5 相同
    reg_full = make_reg().fit(df, y_log)
    sm_pred = smf.ols(M5_FORMULA, data=df).fit().predict(df)
    diff = float(np.max(np.abs(reg_full.predict(df) - sm_pred)))
    assert diff < 1e-6, f"迴歸預測和 statsmodels M5 不同(最大差 {diff})"

    grid, ginfo = decide_grid(sample, len(df), outdir)
    gkf = GroupKFold(n_splits=10)
    rng = np.random.default_rng(SEED)
    folds, times, imps, rf_pars, knn_pars = [], [], [], [], []
    for i, (tr, te) in enumerate(gkf.split(df, y_log, groups), start=1):
        Xtr, Xte = df.iloc[tr], df.iloc[te]
        unseen = int((~Xte.district.isin(set(Xtr.district)) | ~Xte.quarter.isin(set(Xtr.quarter))).sum())
        reg = make_reg().fit(Xtr, y_log[tr])
        t0 = time.time()
        rp = inner_select(lambda l, m: make_rf(l, m, n_jobs), grid, Xtr.reset_index(drop=True), y_log[tr], y_price[tr], groups[tr])
        rf = make_rf(*rp, n_jobs).fit(Xtr, y_log[tr])
        sec = time.time() - t0
        kp = inner_select(make_knn, KNN_GRID, Xtr.reset_index(drop=True), y_log[tr], y_price[tr], groups[tr])
        knn = make_knn(kp).fit(Xtr, y_log[tr])
        row = {"fold": i, "n_train": len(tr), "n_test": len(te), "b_train": len(set(groups[tr])), "b_test": len(set(groups[te])),
               "未見類別筆數": unseen}
        for name, m in [("迴歸", reg), ("RF", rf), ("kNN", knn)]:
            p = m.predict(Xte)
            row[f"MAPE_{name}"] = mape(y_price[te], p)
            row[f"RMSE_{name}"] = float(np.sqrt(np.mean((np.exp(p) - y_price[te]) ** 2)))
        folds.append(row); rf_pars.append(rp); knn_pars.append(kp)
        times.append({"fold": i, "seconds": sec, "n_rows": len(df), "n_train": len(tr), "n_jobs": n_jobs, "cpu_count": cpu})
        k_imp = min(2000, len(te))
        idx = rng.choice(len(te), k_imp, replace=False)
        pi = permutation_importance(rf, Xte.iloc[idx][CONT + BIN + CAT], y_log[te][idx], scoring="neg_mean_absolute_error",
                                    n_repeats=5, random_state=SEED)
        imps.append(pd.Series(pi.importances_mean, index=CONT + BIN + CAT, name=i))
        row["重要度抽樣筆數"] = k_imp
    pd.DataFrame(times).to_csv(outdir / "執行時間.csv", index=False, lineterminator="\n")

    F = pd.DataFrame(folds)
    rho = float(np.mean(F.n_test / F.n_train))
    tests = []
    for a, b in [("RF", "迴歸"), ("kNN", "迴歸"), ("RF", "kNN")]:
        t, p = nb_ttest(F[f"MAPE_{a}"] - F[f"MAPE_{b}"], rho)
        tests.append({"比較": f"{a} vs {b}", "平均 MAPE 差": float((F[f'MAPE_{a}'] - F[f'MAPE_{b}']).mean()), "t": t, "p": p})
    ph = holm([x["p"] for x in tests])
    for x, h in zip(tests, ph):
        x["Holm 後"] = h
    sig = {x["比較"]: (x["Holm 後"] < 0.05, x["平均 MAPE 差"]) for x in tests}
    rf_better = sig["RF vs 迴歸"][0] and sig["RF vs 迴歸"][1] < 0
    knn_better = sig["kNN vs 迴歸"][0] and sig["kNN vs 迴歸"][1] < 0
    if rf_better and knn_better:
        if sig["RF vs kNN"][0]:
            chosen = "RF" if sig["RF vs kNN"][1] < 0 else "kNN"
        else:
            chosen = "RF" if F.MAPE_RF.mean() <= F.MAPE_kNN.mean() else "kNN"
    elif rf_better:
        chosen = "RF"
    elif knn_better:
        chosen = "kNN"
    else:
        chosen = "迴歸"

    # 最終模型
    allX = df
    rp_final = inner_select(lambda l, m: make_rf(l, m, n_jobs), grid, allX, y_log, y_price, groups)
    rf_final = make_rf(*rp_final, n_jobs).fit(allX, y_log)
    if chosen == "RF":
        final, fpar = rf_final, rp_final
    elif chosen == "kNN":
        kp_final = inner_select(make_knn, KNN_GRID, allX, y_log, y_price, groups)
        final, fpar = make_knn(kp_final).fit(allX, y_log), kp_final
    else:
        final, fpar = reg_full, "無"
    big = ROOT / "data" / "processed" / "EX01"
    saved = []
    for name, m in [("model.joblib", final)] + ([("rf_model.joblib", rf_final)] if chosen != "RF" else []):
        p = outdir / name
        joblib.dump(m, p)
        if p.stat().st_size > 50 * 1024 ** 2:
            big.mkdir(parents=True, exist_ok=True)
            q = big / name; p.replace(q); p = q
        saved.append(f"`{p.relative_to(ROOT).as_posix()}`(SHA-256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}…)")

    # 部分依賴
    pd_el = pdp(rf_final, df, range(1, 21), df.elevator == 1)
    pd_wu = pdp(rf_final, df, range(1, 6), df.elevator == 0)
    dp_e7 = d_pdp(rf_final, df[df.bgroup == "E7"]) if (df.bgroup == "E7").any() else np.nan
    dp_w5 = d_pdp(rf_final, df[df.bgroup == "W5"]) if (df.bgroup == "W5").any() else np.nan
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)

    md = ["# EX01 估價模型 — 結果", ""] + [f"- {x}" for x in prov] + [""]
    md += ["## 格點選擇(只依執行時間與筆數)", "", "```", json.dumps(ginfo, ensure_ascii=False, indent=1), "```", ""]
    md += ["## 各折", "", md_table(F), "", f"- ρ(n_test/n_train 的平均)= {rho:.4f}", ""]
    md += ["## 各方法 10 折平均", "", md_table(pd.DataFrame([{"方法": m, "MAPE": F[f'MAPE_{m}'].mean(), "RMSE": F[f'RMSE_{m}'].mean()}
                                                       for m in ("迴歸", "RF", "kNN")])), ""]
    md += ["## Nadeau–Bengio 修正成對 t 檢定(雙尾 m = 3、TOST m = 0)", "", md_table(pd.DataFrame(tests)), ""]
    md += [f"- **選出的估價器:{chosen}**(超參數 {fpar})", "- " + ("沒有證據顯示 RF 或 kNN 比迴歸準。" if chosen == "迴歸" else f"{chosen} 比迴歸顯著較準(Holm 後)。"),
           "- 各折 RF 選出的超參數:" + "、".join(map(str, rf_pars)), "- 各折 kNN 選出的 k:" + "、".join(map(str, knn_pars)),
           "- 模型檔:" + ";".join(saved), ""]
    md += ["## 部分依賴(只做描述)", "",
           f"- D_pdp(E7 子集)= {dp_e7:.4f};D_pdp(W5 子集)= {dp_w5:.4f}(log 尺度)",
           "- D_pdp 是「同一批物件把樓層改成 3、4、5 樓」的反事實平均，和 IN02 的格平均差估計對象不同。", "",
           md_table(pd.DataFrame(pd_el, columns=["樓層", "有電梯 PD(萬/坪)", "列數"])), "",
           md_table(pd.DataFrame(pd_wu, columns=["樓層", "無電梯 PD(萬/坪)", "列數"])), ""]
    md += ["## 變數重要度(permutation,各折測試資料，只做呈現；樓層衍生欄位彼此相關，不能解讀為因果)", "",
           md_table(imp.rename("平均重要度").reset_index().rename(columns={"index": "特徵"})), ""]
    (outdir / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    for m in ("迴歸", "RF", "kNN"):
        ax.plot(F.fold, F[f"MAPE_{m}"], marker="o", label={"迴歸": "Regression"}.get(m, m))
    ax.set_xlabel("fold"); ax.set_ylabel("MAPE"); ax.legend(); fig.tight_layout(); fig.savefig(outdir / "圖" / "各折MAPE.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([k for k, *_ in pd_el], [v for _, v, _ in pd_el], marker="o", label="elevator")
    ax.plot([k for k, *_ in pd_wu], [v for _, v, _ in pd_wu], marker="s", label="walk-up")
    ax.set_xlabel("floor"); ax.set_ylabel("partial dependence (10k NTD/ping)"); ax.legend(); fig.tight_layout()
    fig.savefig(outdir / "圖" / "部分依賴.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5)); imp.iloc[::-1].plot.barh(ax=ax); fig.tight_layout()
    fig.savefig(outdir / "圖" / "變數重要度.png", dpi=150); plt.close(fig)
    (outdir / "出處.md").write_text("\n".join(["# EX01 圖片出處", ""] + [f"- {x}" for x in prov] + [
        "", "- `圖/各折MAPE.png`、`圖/部分依賴.png`、`圖/變數重要度.png`"]), encoding="utf-8", newline="\n")
    print(f"EX01 完成({sample});選出 {chosen}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--outdir", default=str(ROOT / "analysis" / "extra_analysis" / "EX01"))
    a = ap.parse_args()
    main(a.sample, Path(a.outdir))
