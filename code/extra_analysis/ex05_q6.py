# 依據 plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag: EX05-v3-locked)第 6 節 Q6
"""EX05 Q6:EX01 三種方法加入位置特徵後的估價誤差(事後探索)。

RF、kNN 以 cuML 在 GPU 上執行(`ismesid` 2026-12-10 決定：屬實作細節，不另寫計畫版本；
cuML 的 RF 以分箱方式找切點，數字不會和 EX01 的 sklearn 結果完全相同，
但同一分組下「有 / 沒有位置特徵」兩個版本用同一套實作、同一份切分)。

步驟:
1. 本機:python code/extra_analysis/ex05_q6.py prepare
   → data/processed/EX05/q6_input.csv.gz、q6_meta.json(樣本、特徵、內外層折別，不跑任何模型)
2. GPU(Colab / Kaggle,見 ex05_q6_colab.ipynb):python ex05_q6.py run --input q6_input.csv.gz --meta q6_meta.json --out q6_folds.csv
3. 本機：把 q6_folds.csv 放回 data/processed/EX05/,執行 python code/extra_analysis/ex05_location.py
   (檢定、Holm、95% CI 與圖寫進 analysis/extra_analysis/EX05/結果.md)

`run` 只需要 numpy、pandas、cuML,不讀 repo 的其他檔案。
`--test-cpu` 只供假資料測試程式流程(以 sklearn 代替 cuML),輸入檔名必須含 fake。
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261120
LOC = ["x", "y", "ln_dist_mrt"]
GROUPINGS = {"loc": "主要(200 公尺方格分組)", "bld": "敏感度(建物分組，同 EX01)"}
VERSIONS = {"base": "沒有位置特徵", "loc": "有位置特徵"}
RF_MAX_DEPTH = 32       # cuML 需要上限；sklearn 為不限。min_samples_leaf 已限制葉節點大小
RF_N_BINS = 128         # cuML 預設
RF_N_STREAMS = 1        # 1 才能以 random_state 重現


# ---------------------------------------------------------------- 1. prepare(本機)
def prepare(root: Path) -> None:
    sys.path.insert(0, str(root / "code" / "common"))
    sys.path.insert(0, str(root / "code" / "inclass_analysis"))
    sys.path.insert(0, str(root / "code" / "extra_analysis"))
    from sklearn.model_selection import GroupKFold
    from load import load_sample
    from m5_spec import numeric_design, prepare as m5_prepare
    import ex01_models as e1
    from ex05_location import location_features

    grid_file = root / "analysis" / "extra_analysis" / "EX01" / "格點決定.json"
    if not grid_file.exists():
        raise SystemExit("analysis/extra_analysis/EX01/格點決定.json 不存在，停止(v3 第 6 節第 3 點)")
    grid_name = json.loads(grid_file.read_text(encoding="utf-8"))["格點"]
    grid = e1.RF_GRID if grid_name == "完整 8 組" else e1.RF_REDUCED

    # EX01 的樣本，再取建物比對成功的列
    df = m5_prepare(load_sample("confirm", main_only=True))
    df = df[df.cov_complete == 1].dropna(subset=e1.NEED).copy()
    n_ex01 = len(df)
    _, feat = location_features()
    df = df.merge(feat, on="building_id", how="inner")
    df["ln_area"] = np.log(df["area_ping"])
    df = df.sort_values(["building_id", "編號"], kind="mergesort").reset_index(drop=True)
    df["row_id"] = np.arange(len(df))

    out = pd.DataFrame({"row_id": df.row_id, "building_id": df.building_id, "loc_group": df.loc_group,
                        "y_log": df.log_price, "y_price": df.price_ping})
    # RF / kNN 特徵(類別變數 one-hot,全部類別；訓練折沒出現的類別在 RF 不會被用來切分，在 kNN 只對所有鄰居加同一常數)
    for c in e1.CONT + e1.BIN + LOC:
        out[f"t_{c}"] = df[c].astype(float)
    for c in e1.CAT:
        for v in sorted(df[c].astype(str).unique()):
            out[f"c_{c}={v}"] = (df[c].astype(str) == v).astype(float)
    # 迴歸設計矩陣:M5 數值項 + 類別 drop first(和 EX01 make_reg 相同)
    nd = numeric_design(df)
    for c in nd.columns:
        out[f"r_{c}"] = nd[c].astype(float).values
    for c in e1.M5_CATEGORICAL:
        for v in sorted(df[c].astype(str).unique())[1:]:
            out[f"r_{c}={v}"] = (df[c].astype(str) == v).astype(float)

    out = out.copy()
    # 迴歸設計矩陣檢查：預測值和 statsmodels M5 相同(同 EX01 的檢查)
    import statsmodels.formula.api as smf
    from m5_spec import M5_FORMULA
    R = np.column_stack([np.ones(len(out)), out[[c for c in out.columns if c.startswith("r_")]].values])
    beta, *_ = np.linalg.lstsq(R, out.y_log.values, rcond=None)
    diff = float(np.max(np.abs(R @ beta - smf.ols(M5_FORMULA, data=df).fit().predict(df).values)))
    assert diff < 1e-6, f"迴歸設計矩陣和 statsmodels M5 不同(最大差 {diff})"
    # 內外層折別：主要 = loc_group(依 loc_group、編號 穩定排序);敏感度 = building_id(依 building_id、編號)
    for g, key in [("loc", "loc_group"), ("bld", "building_id")]:
        order = df.sort_values([key, "編號"], kind="mergesort").index.values
        d = df.loc[order]
        outer = np.full(len(df), -1)
        inner = {k: np.full(len(df), -1) for k in range(1, 11)}
        for k, (tr, te) in enumerate(GroupKFold(n_splits=10).split(d, groups=d[key].values), start=1):
            outer[order[te]] = k
            dtr = d.iloc[tr]
            for j, (_, ite) in enumerate(GroupKFold(n_splits=3).split(dtr, groups=dtr[key].values)):
                inner[k][order[tr[ite]]] = j
        out[f"outer_{g}"] = outer
        for k in range(1, 11):
            out[f"inner_{g}_{k}"] = inner[k]
        assert (outer >= 1).all()

    dst = root / "data" / "processed" / "EX05"
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / "q6_input.csv.gz", index=False, lineterminator="\n")
    meta = {"plan": "plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag EX05-v3-locked)",
            "seed": SEED, "rf_grid": [list(p) for p in grid], "rf_grid_name": grid_name, "knn_grid": e1.KNN_GRID,
            "rf_n_estimators": 500, "rf_max_depth": RF_MAX_DEPTH, "rf_n_bins": RF_N_BINS, "rf_n_streams": RF_N_STREAMS,
            "cont": e1.CONT, "bin": e1.BIN, "cat": e1.CAT, "loc": LOC,
            "n_ex01_sample": n_ex01, "n": len(df), "n_buildings": int(df.building_id.nunique()),
            "n_loc_groups": int(df.loc_group.nunique())}
    (dst / "q6_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Q6 輸入完成:{len(df)} 筆(EX01 樣本 {n_ex01} 筆)、{df.building_id.nunique()} 棟、"
          f"{df.loc_group.nunique()} 個方格 → {dst / 'q6_input.csv.gz'}")


# ---------------------------------------------------------------- 2. run(GPU)
def _backend(test_cpu: bool):
    if test_cpu:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.neighbors import KNeighborsRegressor

        def rf(n_estimators, leaf, mf, seed, **_):
            return RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=leaf, max_features=mf,
                                         random_state=seed, n_jobs=-1)

        def knn(k):
            return KNeighborsRegressor(n_neighbors=k)
        return rf, knn, "sklearn(只供假資料測試)"
    import cuml
    from cuml.ensemble import RandomForestRegressor
    from cuml.neighbors import KNeighborsRegressor

    def rf(n_estimators, leaf, mf, seed, max_depth, n_bins, n_streams):
        return RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=leaf, max_features=mf,
                                     max_depth=max_depth, n_bins=n_bins, n_streams=n_streams,
                                     bootstrap=True, max_samples=1.0, random_state=seed)

    def knn(k):
        return KNeighborsRegressor(n_neighbors=k, algorithm="brute", metric="euclidean")
    return rf, knn, f"cuML {cuml.__version__}"


def _np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _mape(y_price, pred_log):
    return float(np.mean(np.abs(np.exp(np.asarray(pred_log, dtype=float)) - y_price) / y_price))


def run(inp: Path, meta_path: Path, out: Path, test_cpu: bool) -> None:
    if test_cpu and "fake" not in inp.name:
        raise SystemExit("--test-cpu 只能用於檔名含 fake 的假資料")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    make_rf, make_knn, impl = _backend(test_cpu)
    df = pd.read_csv(inp)
    y_log, y_price = df.y_log.values.astype(np.float32), df.y_price.values.astype(float)
    cat_cols = [c for c in df.columns if c.startswith("c_")]
    reg_base = [c for c in df.columns if c.startswith("r_")]
    cols = {
        "base": {"rf": [f"t_{c}" for c in meta["cont"] + meta["bin"]] + cat_cols,
                 "knn_cont": [f"t_{c}" for c in meta["cont"]], "knn_rest": [f"t_{c}" for c in meta["bin"]] + cat_cols,
                 "reg": reg_base},
        "loc": {"rf": [f"t_{c}" for c in meta["cont"] + meta["bin"] + meta["loc"]] + cat_cols,
                "knn_cont": [f"t_{c}" for c in meta["cont"] + meta["loc"]], "knn_rest": [f"t_{c}" for c in meta["bin"]] + cat_cols,
                "reg": reg_base + ["t_ln_dist_mrt"]},
    }
    rf_grid = [tuple(p) for p in meta["rf_grid"]]
    rf_kw = dict(n_estimators=meta["rf_n_estimators"], seed=meta["seed"], max_depth=meta["rf_max_depth"],
                 n_bins=meta["rf_n_bins"], n_streams=meta["rf_n_streams"])

    def fit_reg(X, y):
        X1 = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(X1, y.astype(float), rcond=None)
        return beta

    def pred_reg(beta, X):
        return np.column_stack([np.ones(len(X)), X]) @ beta

    def knn_mat(c, tr, te):
        A = df[c["knn_cont"]].values
        mu, sd = A[tr].mean(0), A[tr].std(0)
        sd[sd == 0] = 1.0
        Z = np.column_stack([(A - mu) / sd, df[c["knn_rest"]].values]).astype(np.float32)
        return Z[tr], Z[te]

    def inner_select(kind, c, tr, inner_lab):
        scores = []
        grid = rf_grid if kind == "rf" else meta["knn_grid"]
        for p in grid:
            s = []
            for j in range(3):
                itr, ite = tr[inner_lab[tr] != j], tr[inner_lab[tr] == j]
                if kind == "rf":
                    X = df[c["rf"]].values.astype(np.float32)
                    m = make_rf(leaf=p[0], mf=p[1], **rf_kw).fit(X[itr], y_log[itr])
                    pr = m.predict(X[ite])
                else:
                    Xa, Xb = knn_mat(c, itr, ite)
                    pr = make_knn(int(p)).fit(Xa, y_log[itr]).predict(Xb)
                s.append(_mape(y_price[ite], _np(pr)))
            scores.append(float(np.mean(s)))
        return grid[int(np.argmin(scores))]

    rows = []
    t_all = time.time()
    for g in ("loc", "bld"):
        outer = df[f"outer_{g}"].values
        for k in range(1, 11):
            tr, te = np.where(outer != k)[0], np.where(outer == k)[0]
            inner_lab = df[f"inner_{g}_{k}"].values
            for v in ("base", "loc"):
                c = cols[v]
                t0 = time.time()
                beta = fit_reg(df[c["reg"]].values[tr], y_log[tr])
                p_reg = pred_reg(beta, df[c["reg"]].values[te])
                rp = inner_select("rf", c, tr, inner_lab)
                X = df[c["rf"]].values.astype(np.float32)
                p_rf = _np(make_rf(leaf=rp[0], mf=rp[1], **rf_kw).fit(X[tr], y_log[tr]).predict(X[te]))
                kp = inner_select("knn", c, tr, inner_lab)
                Xa, Xb = knn_mat(c, tr, te)
                p_knn = _np(make_knn(int(kp)).fit(Xa, y_log[tr]).predict(Xb))
                sec = time.time() - t0
                for meth, p, par in [("迴歸", p_reg, "無"), ("RF", p_rf, str(rp)), ("kNN", p_knn, str(kp))]:
                    rows.append({"grouping": g, "version": v, "method": meth, "fold": k, "n_train": len(tr),
                                 "n_test": len(te), "MAPE": _mape(y_price[te], p), "params": par, "seconds": round(sec, 1)})
                print(f"[{g} {v} fold {k}] RF {rp} kNN {kp}  {sec:.0f}s(累計 {time.time() - t_all:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")   # 每折寫一次，斷線時保留進度

    env = {"實作": impl, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "總秒數": round(time.time() - t_all, 1), "輸入": inp.name, "筆數": len(df)}
    try:
        import subprocess
        env["GPU"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                    capture_output=True, text=True).stdout.strip().replace("\n", ", ")
    except Exception:
        env["GPU"] = "未知"
    lines = [f"# {k}: {v}" for k, v in env.items()]
    body = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
    out.write_text("\n".join(lines) + "\n" + body, encoding="utf-8")
    print(f"Q6 完成 → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--input", required=True)
    r.add_argument("--meta", required=True)
    r.add_argument("--out", default="q6_folds.csv")
    r.add_argument("--test-cpu", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(Path(__file__).resolve().parents[2])
    else:
        run(Path(a.input), Path(a.meta), Path(a.out), a.test_cpu)
