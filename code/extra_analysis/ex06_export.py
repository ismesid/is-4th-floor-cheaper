# 依據 plan/extra_analysis/EX06_估價器網站/v2.md(tag: EX06-v2-locked)
"""EX06 估價器網站：縮小 RF 的候選比較、選模、合理區間、匯出網站用模型。

用法:python code/extra_analysis/ex06_export.py [--sample confirm|explore] [--test]
    --test 只供假資料測試：不讀 EX01 的結果檔(不 assert 筆數與各折、不判斷採用條件)。

產出:
    analysis/extra_analysis/EX06/結果.md
    docs/estimator/model.bin.gz、docs/estimator/meta.json(網站用，由本程式產生，不手動修改)
    data/processed/EX06/check.csv(一致性檢查用，不上 GitHub)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
sys.path.insert(0, str(ROOT / "code" / "inclass_analysis"))
sys.path.insert(0, str(ROOT / "code" / "extra_analysis"))
from load import load_sample, provenance  # noqa: E402
from m5_spec import M5_FORMULA, M5_NUMERIC, numeric_design, prepare  # noqa: E402
from report import md_table  # noqa: E402
from ex01_models import BIN, CAT, CONT, NEED, SEED, make_reg, make_rf, mape  # noqa: E402

PLAN = "plan/extra_analysis/EX06_估價器網站/v2.md(tag EX06-v2-locked)"
SCRIPT = "code/extra_analysis/ex06_export.py"
LEAVES = [1, 3, 5, 10]
KS = [50, 100, 200, 300]
MAXF = 0.33
SIZE_CAP = 50 * 2 ** 20          # 50 MiB
TIE_PP = 0.001                   # 0.1 個百分點
ACCEPT_PP = 0.005                # 0.5 個百分點
COMBO_MIN = 30
LEAF_CODE = 255
NODE = np.dtype([("f", "u1"), ("v", "<f8"), ("r", "<u4")])   # 13 bytes,不對齊
assert NODE.itemsize == 13
# 網站表單上的原始欄位(v2 第 6.7 節第 1 點；季別在一致性檢查時用各列實際的 quarter)
RAW = ["district", "btype", "elevator", "floor", "total_floors", "age", "area_ping", "rooms", "has_mgmt",
       "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish", "quarter"]
HEADER = "**應用(事後):不檢定任何研究假設，結果不改變任何已鎖定計畫的結論**"


# ---------------------------------------------------------------- 匯出格式(v2 第 6.6 節，寫死)
def tree_nodes(est) -> np.ndarray:
    t = est.tree_
    n = t.node_count
    left, right = t.children_left, t.children_right
    internal = left != -1
    # scikit-learn 的深度優先建樹：節點編號就是前序，左子節點 = 下一個節點
    assert np.all(left[internal] == np.nonzero(internal)[0] + 1), "節點不是前序排列"
    assert t.feature[internal].max(initial=0) < LEAF_CODE
    a = np.zeros(n, dtype=NODE)
    a["f"] = np.where(internal, t.feature, LEAF_CODE)
    a["v"] = np.where(internal, t.threshold, t.value[:, 0, 0])
    a["r"] = np.where(internal, right, 0)
    return a


def export_bytes(estimators, n_features: int) -> bytes:
    parts = [b"EX06RF1", struct.pack("<II", len(estimators), n_features)]
    for e in estimators:
        a = tree_nodes(e)
        parts += [struct.pack("<I", len(a)), a.tobytes()]
    return gzip.compress(b"".join(parts), compresslevel=9, mtime=0)


# ---------------------------------------------------------------- EX01 結果
def ex01_folds() -> pd.DataFrame:
    s = (ROOT / "analysis" / "extra_analysis" / "EX01" / "結果.md").read_text(encoding="utf-8")
    block = s.split("## 各折", 1)[1].split("\n\n")[1]
    lines = [l for l in block.splitlines() if l.startswith("|") and not l.startswith("|---")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines[1:]]
    return pd.DataFrame(rows, columns=head).apply(pd.to_numeric)


def nn(x):
    """NaN → None(JSON 的 null)。"""
    return None if x != x else x


def nb_ci(d, rho):
    d = np.asarray(d)
    se = math.sqrt((1 / len(d) + rho) * d.var(ddof=1))
    t = stats.t.ppf(0.975, len(d) - 1)
    return d.mean(), d.mean() - t * se, d.mean() + t * se


# ---------------------------------------------------------------- 主程式
def rf_pipe(leaf, n_trees):
    p = make_rf(leaf, MAXF, -1)
    p.set_params(rf__n_estimators=n_trees)
    return p


def dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def tree_preds(pipe, X) -> np.ndarray:
    """每棵樹的預測(列 = 樹)。"""
    Xt = dense(pipe[:-1].transform(X)).astype(np.float32)
    return np.vstack([e.predict(Xt) for e in pipe[-1].estimators_])


def check_prefix(df, y) -> None:
    """v2 第 6.1 節：前 k 棵樹 = n_estimators=k 的模型。"""
    sub, ys = df.iloc[:3000], y[:3000]
    a = rf_pipe(5, 300).fit(sub, ys)
    b = rf_pipe(5, 50).fit(sub, ys)
    for ea, eb in zip(a[-1].estimators_[:50], b[-1].estimators_):
        assert ea.random_state == eb.random_state and ea.tree_.node_count == eb.tree_.node_count
    pa = tree_preds(a, sub)[:50].mean(axis=0)
    assert np.max(np.abs(pa - b.predict(sub))) < 1e-12, "前 k 棵樹的預測和 n_estimators=k 不同"


def main(sample: str, test: bool) -> None:
    df = prepare(load_sample(sample, main_only=True))
    df = df[df.cov_complete == 1].dropna(subset=NEED).copy()
    df["ln_area"] = np.log(df["area_ping"])
    df = df.sort_values(["building_id", "編號"], kind="mergesort").reset_index(drop=True)
    prov = provenance(PLAN, SCRIPT, df) + [f"scikit-learn {sklearn.__version__}"]
    y_log, y_price, groups = df["log_price"].values, df["price_ping"].values, df["building_id"].values
    out = ROOT / "analysis" / "extra_analysis" / "EX06"
    site = ROOT / "docs" / "estimator"
    work = ROOT / "data" / "processed" / "EX06"
    for p in (out, site, work):
        p.mkdir(parents=True, exist_ok=True)

    ex = None if test else ex01_folds()
    if ex is not None:
        assert len(df) == 59686, f"樣本 {len(df)} 筆 ≠ EX01 的 59,686"
    folds = list(GroupKFold(n_splits=10).split(df, y_log, groups))
    fold_of = np.empty(len(df), dtype=int)
    for i, (tr, te) in enumerate(folds):
        fold_of[te] = i
        if ex is not None:
            r = ex.iloc[i]
            got = (len(tr), len(te), len(set(groups[tr])), len(set(groups[te])))
            assert got == (r.n_train, r.n_test, r.b_train, r.b_test), f"第 {i + 1} 折和 EX01 不同:{got}"
    check_prefix(df, y_log)
    print("切分與前 k 棵樹檢查通過")

    # 6.2 各候選的 10 折誤差
    oof = {(l, k): np.empty(len(df)) for l in LEAVES for k in KS}
    rows = []
    for leaf in LEAVES:
        for i, (tr, te) in enumerate(folds):
            m = rf_pipe(leaf, max(KS)).fit(df.iloc[tr], y_log[tr])
            P = np.cumsum(tree_preds(m, df.iloc[te]), axis=0)
            for k in KS:
                p = P[k - 1] / k
                oof[(leaf, k)][te] = p
                rows.append({"leaf": leaf, "k": k, "fold": i + 1, "MAPE": mape(y_price[te], p),
                             "RMSE": float(np.sqrt(np.mean((np.exp(p) - y_price[te]) ** 2)))})
            del m
            print(f"leaf={leaf} 第 {i + 1} 折完成")
    F = pd.DataFrame(rows)

    # 6.3 大小(全部樣本訓練)
    sizes, finals = {}, {}
    for leaf in LEAVES:
        m = rf_pipe(leaf, max(KS)).fit(df, y_log)
        nf = dense(m[:-1].transform(df.iloc[:1])).shape[1]
        for k in KS:
            sizes[(leaf, k)] = len(export_bytes(m[-1].estimators_[:k], nf))
        finals[leaf] = m
        print(f"leaf={leaf} 大小:" + "、".join(f"{k} 棵 {sizes[(leaf, k)] / 2 ** 20:.1f} MiB" for k in KS))

    cand = F.groupby(["leaf", "k"]).agg(MAPE=("MAPE", "mean"), RMSE=("RMSE", "mean")).reset_index()
    cand["gzip_bytes"] = [sizes[(l, k)] for l, k in zip(cand.leaf, cand.k)]
    cand["MiB"] = cand.gzip_bytes / 2 ** 20
    cand["≤ 50 MiB"] = cand.gzip_bytes <= SIZE_CAP

    # 6.4 選模
    ok = cand[cand["≤ 50 MiB"]]
    ex_rf = float(ex.MAPE_RF.mean()) if ex is not None else float("nan")
    md = ["# EX06 估價器網站 — 結果", "", HEADER, ""] + [f"- {x}" for x in prov] + [""]
    md += ["## 候選模型(6.2–6.3)", "", f"- `max_features` = {MAXF}(沿用 EX01);每個候選的 10 折平均", "",
           md_table(cand), ""]
    if ok.empty:
        md += ["**沒有候選在 50 MiB 以內，停止(6.4 第 5 點)。**"]
        (out / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
        raise SystemExit("沒有候選在 50 MiB 以內，停止")
    mmin = ok.MAPE.min()
    near = ok[ok.MAPE <= mmin + TIE_PP].sort_values(["gzip_bytes", "k"])
    ch = near.iloc[0]
    leaf, k = int(ch.leaf), int(ch.k)
    accept = test or ch.MAPE <= ex_rf + ACCEPT_PP
    md += ["## 選模(6.4)", "",
           f"- 50 MiB 以內 MAPE 最小 = {mmin:.4%};差 0.1 個百分點以內的候選中，檔案最小者:**min_samples_leaf = {leaf}、{k} 棵樹**"
           f"(MAPE {ch.MAPE:.4%},gzip {ch.MiB:.1f} MiB)",
           f"- EX01 RF 的 10 折平均 MAPE(各折表 10 個值的平均)= {ex_rf:.4%};採用條件 ≤ {ex_rf + ACCEPT_PP:.4%} → "
           + ("**符合**" if accept else "**不符合，停止(6.4 第 5 點)**"), ""]
    if ex is not None:
        d = F[(F.leaf == leaf) & (F.k == k)].sort_values("fold").MAPE.values - ex.MAPE_RF.values
        rho = float(np.mean(ex.n_test / ex.n_train))
        mean_d, lo, hi = nb_ci(d, rho)
        md += [f"- 和 EX01 RF 的逐折差(只做描述):平均 {mean_d * 100:+.3f} 個百分點(Nadeau–Bengio 95% CI "
               f"{lo * 100:+.3f} ~ {hi * 100:+.3f};ρ = {rho:.4f})。EX01 各折 MAPE 只到小數第 4 位，誤差約 0.005 個百分點", ""]
    md += ["- 用同一份 10 折 MAPE 選模又報告，會有輕微的樂觀偏誤；報告寫「約」。", ""]
    if not accept:
        (out / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
        raise SystemExit("不符合採用條件，停止，交給 ismesid 決定")

    # 6.5 合理區間(交叉擬合涵蓋率)
    r = y_price / np.exp(oof[(leaf, k)])
    btype = df["btype"].values

    def crossfit(by_btype: bool) -> np.ndarray:
        inside = np.zeros(len(df), dtype=bool)
        for i in range(10):
            te, tr = fold_of == i, fold_of != i
            for b in (np.unique(btype) if by_btype else [None]):
                s_te = te & (btype == b) if by_btype else te
                s_tr = tr & (btype == b) if by_btype else tr
                q = np.quantile(r[s_tr], [0.1, 0.9])
                inside[s_te] = (r[s_te] >= q[0]) & (r[s_te] <= q[1])
        return inside

    def cov_table(inside):
        t = pd.DataFrame({"inside": inside, "btype": btype, "city": df.city.map({"A": "臺北市", "F": "新北市"})})
        rows = [{"組別": "整體", "筆數": len(t), "涵蓋率": t.inside.mean()}]
        rows += [{"組別": g, "筆數": int(len(s)), "涵蓋率": s.inside.mean()} for g, s in t.groupby("btype")]
        rows += [{"組別": g, "筆數": int(len(s)), "涵蓋率": s.inside.mean()} for g, s in t.groupby("city")]
        return pd.DataFrame(rows)

    cov = cov_table(crossfit(False))
    bt = cov[cov.組別.isin(np.unique(btype))]
    by_btype = bool(((bt.涵蓋率 < 0.7) | (bt.涵蓋率 > 0.9)).any())
    if by_btype:
        interval = {b: list(np.quantile(r[btype == b], [0.1, 0.9])) for b in np.unique(btype)}
        cov2 = cov_table(crossfit(True))
    else:
        q = list(np.quantile(r, [0.1, 0.9]))
        interval = {b: q for b in np.unique(btype)}
    md += ["## 合理區間(6.5)", "", "- 比值 r = 實際單價 / 樣本外預測；交叉擬合：每折用其他 9 折的 r 算第 10、90 百分位", "",
           "### 整體區間的交叉擬合涵蓋率", "", md_table(cov), ""]
    if by_btype:
        md += ["- 有建物型態的涵蓋率不在 70%–90%,**改用各建物型態分別的區間(備案)**", "", "### 各建物型態區間的交叉擬合涵蓋率", "",
               md_table(cov2), ""]
    else:
        md += ["- 三種建物型態的涵蓋率都在 70%–90%,使用整體區間", ""]
    md += ["- 網站使用的區間(全部 r 的百分位):", "",
           md_table(pd.DataFrame([{"btype": b, "下界倍數": v[0], "上界倍數": v[1]} for b, v in interval.items()])), "",
           "- 樣本外預測來自用 90% 資料訓練的模型，網站的模型用全部資料，區間可能略寬。", ""]

    # 最終模型：RF(選出的候選)與迴歸
    rf = finals[leaf]
    rf[-1].estimators_ = rf[-1].estimators_[:k]
    rf[-1].n_estimators = k
    reg = make_reg().fit(df, y_log)
    diff = float(np.max(np.abs(reg.predict(df) - smf.ols(M5_FORMULA, data=df).fit().predict(df))))
    assert diff < 1e-6, f"迴歸預測和 statsmodels M5 不同(最大差 {diff})"
    rf_ct, reg_ct = rf[0], reg[0]
    nf = dense(rf_ct.transform(df.iloc[:1])).shape[1]
    blob = export_bytes(rf[-1].estimators_, nf)
    assert len(blob) == sizes[(leaf, k)]
    (site / "model.bin.gz").write_bytes(blob)

    rf_cats = rf_ct.named_transformers_["cat"].categories_
    reg_oh = reg_ct.named_transformers_["cat"]
    coef = reg[-1].coef_
    n_num = len(M5_NUMERIC)
    reg_cat = {}
    pos = n_num
    for name, cats, drop in zip(CAT, reg_oh.categories_, reg_oh.drop_idx_):
        keep = [c for j, c in enumerate(cats) if j != drop]
        reg_cat[name] = {"base": str(cats[drop]), "coef": {str(c): float(coef[pos + j]) for j, c in enumerate(keep)}}
        pos += len(keep)
    assert pos == len(coef)
    combos = df.groupby(["btype", "elevator", "total_floors"]).size()
    ranges = {c: [float(df[c].min()), float(df[c].max())] for c in ["age", "area_ping", "total_floors", "rooms", "floor"]}
    reg_mape = float(ex["MAPE_迴歸"].mean()) if ex is not None else float("nan")
    reg_rmse = float(ex["RMSE_迴歸"].mean()) if ex is not None else float("nan")
    meta = {
        "plan": PLAN, "script": SCRIPT, "provenance": prov,
        "rf": {"features": CONT + BIN + [f"{n}={c}" for n, cs in zip(CAT, rf_cats) for c in cs],
               "cont": CONT, "bin": BIN, "cat": {n: [str(c) for c in cs] for n, cs in zip(CAT, rf_cats)},
               "min_samples_leaf": leaf, "n_estimators": k, "max_features": MAXF,
               "mape": float(ch.MAPE), "rmse": float(ch.RMSE), "gzip_bytes": int(len(blob))},
        "reg": {"intercept": float(reg[-1].intercept_), "numeric": dict(zip(M5_NUMERIC, map(float, coef[:n_num]))),
                "cat": reg_cat, "mape": nn(reg_mape), "rmse": nn(reg_rmse)},
        "ex01_rf_mape": nn(ex_rf),
        "interval": {"by_btype": by_btype, "q": {b: [float(v[0]), float(v[1])] for b, v in interval.items()}},
        "coverage": {"整體": float(cov.涵蓋率.iloc[0])},
        "ranges": ranges,
        "combo_counts": {f"{b}|{int(e)}|{int(t)}": int(n) for (b, e, t), n in combos.items()},
        "combo_min": COMBO_MIN,
        "quarter": str(df["quarter"].max()),
        "districts": sorted(map(str, rf_cats[0])),
        "relpos_digits": 10,
        "n": int(len(df)),
    }
    (site / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8", newline="\n")

    # 一致性檢查用資料(原始欄位 + Python 的衍生欄位與預測)
    chk = df[RAW].copy()
    Xrf = pd.DataFrame(dense(rf_ct.transform(df))[:, :len(CONT + BIN)], columns=CONT + BIN)
    nd = numeric_design(df).add_prefix("reg_")
    chk = pd.concat([chk, Xrf.add_prefix("rf_"), nd], axis=1)
    chk["pred_rf"] = rf.predict(df)
    chk["pred_reg"] = reg.predict(df)
    chk.to_csv(work / "check.csv", index=False, encoding="utf-8", lineterminator="\n")

    md += ["## 網站用模型(6.6)", "",
           f"- RF:min_samples_leaf = {leaf}、{k} 棵樹、max_features = {MAXF};`docs/estimator/model.bin.gz` "
           f"{len(blob):,} bytes({len(blob) / 2 ** 20:.1f} MiB)",
           f"- 迴歸:EX01 的 M5(全部樣本配適，和 statsmodels 的最大差 {diff:.2e});網站顯示的誤差引用 EX01(MAPE {reg_mape:.4%}、RMSE {reg_rmse:.3f})",
           f"- 網站的季別:{meta['quarter']}",
           "- `relpos` 依 PRE01 的輸出檔存成 10 位有效數字(`%.10g`),模型是用這個值訓練的；網站的 JS 也照樣四捨五入。",
           "- 一致性檢查結果見 `一致性檢查.md`(由 `code/tests/ex06_check.mjs` 產生)。", ""]
    (out / "結果.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(f"EX06 完成：leaf={leaf}、{k} 棵、MAPE {ch.MAPE:.4%}、{len(blob) / 2 ** 20:.1f} MiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="confirm", choices=["confirm", "explore"])
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    main(a.sample, a.test)
