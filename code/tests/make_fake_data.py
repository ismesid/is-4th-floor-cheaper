"""產生假資料，供程式測試用(不碰真實資料)。

用法:
    python code/tests/make_fake_data.py <暫存 repo 根目錄> [--n 8000]

在 <根目錄>/data/processed/ 寫出欄位和 PRE02 輸出相同、內容為隨機數的 explore.csv、confirm.csv。
價格依一個已知的假模型產生(4 樓效果 −3%),只用來確認程式跑得動、估計方向正確。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["編號", "src_season", "city", "district", "quarter", "trade_date", "building_id",
        "btype", "bgroup", "floor", "total_floors", "f1", "f2", "f4", "top", "relpos", "relpos_grp",
        "elevator", "price_ping", "log_price", "price_ping_total", "area_ping", "main_area_ping",
        "age", "age0", "age_neg", "rooms", "has_mgmt", "has_park", "has_roof_ext", "has_mezz",
        "has_other_ext", "has_ext", "has_furnish", "x1", "x2", "x3", "x4", "x5", "x6", "main", "cov_complete",
        "split", "split_reason"]


def make(n: int, seed: int, split: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nb = n // 2
    b_type = rng.choice(["公寓", "華廈", "住宅大樓"], nb, p=[0.35, 0.2, 0.45])
    b_tf = np.where(b_type == "公寓", rng.choice([4, 5], nb), rng.integers(6, 30, nb))
    b_city = rng.choice(["A", "F"], nb, p=[0.3, 0.7])
    b_dist = np.array([f"{c}|區{rng.integers(1, 12)}" for c in b_city])
    b_age = np.where(b_type == "公寓", rng.uniform(25, 55, nb), rng.uniform(0, 35, nb))
    bi = rng.integers(0, nb, n)
    tf = b_tf[bi]
    floor = np.array([rng.integers(1, t + 1) for t in tf])
    btype = b_type[bi]
    elev = (btype != "公寓").astype(int)
    age = b_age[bi] + rng.uniform(0, 3, n)
    area = rng.uniform(15, 60, n)
    dist = b_dist[bi]
    dist_eff = {d: rng.normal(0, 0.2) for d in np.unique(b_dist)}
    q = rng.choice([f"{y}Q{k}" for y in (113, 114, 115) for k in (1, 2, 3, 4)] + ["112Q4"], n)
    top = (floor == tf).astype(int)
    lp = (4.0 + np.array([dist_eff[d] for d in dist]) - 0.006 * age + 0.1 * elev
          - 0.03 * (floor == 4) - 0.02 * top * (1 - elev) - 0.01 * (1 - elev) * (floor - 1)
          + rng.normal(0, 0.15, n) + 0.05 * rng.normal(0, 1, nb)[bi])
    price = np.exp(lp)
    rel = floor / tf
    grp = np.where(3 * floor <= tf, "低", np.where(3 * floor <= 2 * tf, "中", "高"))
    bgroup = np.select([(btype == "公寓") & (tf == 4), (btype == "公寓") & (tf == 5), (elev == 1) & (tf >= 7)],
                       ["W4", "W5", "E7"], "other")
    x2 = rng.random(n) < 0.05
    x3 = rng.random(n) < 0.08
    age_obs = np.where(x2, age - 8, age)
    df = pd.DataFrame({
        "編號": [f"{split[0].upper()}{seed}{i:07d}" for i in range(n)], "src_season": "115S1", "city": b_city[bi],
        "district": dist, "quarter": q, "trade_date": "2025-01-01",
        "building_id": [f"{b_city[j]}|假門牌{j}號" for j in bi], "btype": btype, "bgroup": bgroup,
        "floor": floor, "total_floors": tf, "f1": floor == 1, "f2": floor == 2, "f4": floor == 4, "top": top == 1,
        "relpos": rel, "relpos_grp": grp, "elevator": elev, "price_ping": price, "log_price": lp,
        "price_ping_total": price * rng.uniform(1.0, 1.2, n), "area_ping": area, "main_area_ping": area * 0.8,
        "age": age_obs, "age0": np.maximum(age_obs, 0), "age_neg": age_obs < 0, "rooms": rng.integers(1, 5, n),
        "has_mgmt": (elev == 1) | (rng.random(n) < 0.2), "has_park": rng.random(n) < 0.4, "has_roof_ext": (top == 1) & (elev == 0) & (rng.random(n) < 0.5),
        "has_mezz": rng.random(n) < 0.03, "has_other_ext": rng.random(n) < 0.35, "has_furnish": rng.random(n) < 0.02,
        "x1": False, "x2": x2, "x3": x3, "x4": age_obs < 0, "x5": False, "x6": False,
        "split": split, "split_reason": "random" if split == "explore" else "confirm",
    })
    df["has_ext"] = df.has_roof_ext | df.has_mezz | df.has_other_ext
    df["main"] = ~(df.x1 | df.x2 | df.x3 | df.x4 | df.x5 | df.x6)
    df["cov_complete"] = df["age"].notna()
    return df[COLS].sort_values("編號")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=8000)
    a = ap.parse_args()
    out = Path(a.root) / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for s, seed in [("explore", 1), ("confirm", 2)]:
        make(a.n, seed, s).to_csv(out / f"{s}.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"假資料寫到 {out}")
