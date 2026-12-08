# 依據 plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag: EX05-v3-locked)第 3 節
"""EX05 地理編碼：產生 TGOS 上傳檔、下載捷運站點位、合併 TGOS 比對結果。

這支程式**不讀取任何價格欄位**(只讀 building_id、split、main、cov_complete、city、bgroup)。

用法:
    python code/extra_analysis/ex05_geocode.py upload            # 產生 TGOS 批次上傳檔
    python code/extra_analysis/ex05_geocode.py stations          # 下載 TDX 捷運站點位(需環境變數 TDX_CLIENT_ID、TDX_CLIENT_SECRET)
    python code/extra_analysis/ex05_geocode.py tdxlog            # 依已下載的 TDX 檔案補寫下載紀錄
    python code/extra_analysis/ex05_geocode.py merge             # 合併 TGOS 比對結果 → data/processed/geocode.csv
    共同選項:--root 路徑(預設為 repo 根目錄；測試時指向假資料的暫存資料夾)

檔案位置(都在 data/,不上 GitHub):
    data/processed/EX05/tgos_upload/batch_01.csv …   上傳檔(id,Address)
    data/processed/EX05/upload_index.csv             id ↔ building_id 對照
    data/processed/EX05/tgos_result/                 把 TGOS 寄來的成果檔放這裡(檔名不限，.csv)
    data/processed/EX05/tdx/                         TDX 原始 JSON
    data/processed/geocode.csv、data/processed/mrt_stations.csv
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PLAN = "plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag EX05-v3-locked)"
SCRIPT = "code/extra_analysis/ex05_geocode.py"
UPLOAD_COLS = ["id", "Address", "Response_Address", "Response_X", "Response_Y"]
BATCH = 10_000                       # TGOS 一般會員每日 1 萬筆(v3 第 9 節：批次大小可調整)
OPEN_CUTOFF = "2026-09-30"           # 115/09/30
ID_COLS = ["building_id", "split", "main", "cov_complete", "city", "bgroup"]

# v3 第 3.2 節的路線清單(寫死)。TDX 營運單位：TRTC 臺北捷運、NTMC 新北捷運(環狀線)、TYMC 桃園捷運(機場線)。
# 站碼前綴：BR 文湖、R 淡水信義(R22A 新北投)、G 松山新店(G03A 小碧潭)、O 中和新蘆、BL 板南、Y 環狀、A 機場線。
# NTMC 的 V(淡海輕軌)、K(安坑輕軌)不納入。
LINE_RULES = {
    "TRTC": re.compile(r"^(BR|R|G|O|BL)\d+A?$"),
    "NTMC": re.compile(r"^Y\d+$"),
    "TYMC": re.compile(r"^A\d+a?$"),
}
LINE_NAME = {"BR": "文湖線", "R": "淡水信義線", "G": "松山新店線", "O": "中和新蘆線", "BL": "板南線",
             "Y": "環狀線", "A": "桃園機場捷運"}


def to_twd97(lon, lat):
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", "EPSG:3826", always_xy=True)   # TWD97 TM2(121 分帶)
    return t.transform(np.asarray(lon, float), np.asarray(lat, float))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_ids(root: Path) -> pd.DataFrame:
    """讀兩個樣本的建物欄位(不含價格)。"""
    proc = root / "data" / "processed"
    d = pd.concat([pd.read_csv(proc / f"{s}.csv", usecols=ID_COLS, dtype=str, keep_default_na=False)
                   for s in ("confirm", "explore")], ignore_index=True)
    return d


# ---------------------------------------------------------------- upload
def cmd_upload(root: Path) -> None:
    d = read_ids(root)
    # 優先順序(只影響上傳先後，不影響分析):確認樣本 main & cov_complete 的建物先上傳，Q6b、Q6 只用到這些建物
    d["prio"] = np.where((d.split == "confirm") & (d.main == "True") & (d.cov_complete == "True"), 0, 1)
    b = d.groupby("building_id", sort=False)["prio"].min().reset_index()
    b = b.sort_values(["prio", "building_id"], kind="mergesort").reset_index(drop=True)
    b["id"] = [f"B{i + 1:06d}" for i in range(len(b))]
    b["Address"] = b["building_id"].str.replace(r"^[AF]\|", "", regex=True)
    # v3 第 3.1 節：地址 = building_id 去掉前綴，不補字；沒有縣市名的照原樣上傳，比對失敗就算失敗
    no_city = b.loc[~b["Address"].str.match(r"^(臺北市|新北市)"), "Address"].tolist()
    print(f"地址沒有縣市名的建物 {len(no_city)} 個(照原樣上傳):{no_city}")
    b["batch"] = b.index // BATCH + 1
    out = root / "data" / "processed" / "EX05"
    up = out / "tgos_upload"
    up.mkdir(parents=True, exist_ok=True)
    for f in up.glob("batch_*.csv"):
        f.unlink()
    for k, g in b.groupby("batch"):
        # 欄位照 TGOS 門牌檔範本:id,Address,Response_Address,Response_X,Response_Y(後三欄留空，由 TGOS 填回)
        g.assign(Response_Address="", Response_X="", Response_Y="")[UPLOAD_COLS].to_csv(
            up / f"batch_{k:02d}.csv", index=False, encoding="utf-8-sig", lineterminator="\r\n")
    b[["id", "building_id", "Address", "prio", "batch"]].to_csv(out / "upload_index.csv", index=False,
                                                              encoding="utf-8", lineterminator="\n")
    pua = int(b["Address"].str.contains(r"[-]").sum())
    summ = b.groupby("batch").agg(筆數=("id", "size"), 優先建物=("prio", lambda s: int((s == 0).sum())))
    print(f"建物 {len(b)} 個，其中確認樣本 main & cov_complete 的建物 {int((b.prio == 0).sum())} 個(排在前面)")
    print(f"地址含造字(私用區字元)的建物 {pua} 個，TGOS 可能比對失敗")
    print(summ.to_string())
    print(f"上傳檔寫到 {up}")


# ---------------------------------------------------------------- stations
def tdx_get(url: str, token: str):
    import requests
    r = requests.get(url, headers={"Authorization": f"Bearer {token}", "Accept-Encoding": "gzip"}, timeout=60)
    r.raise_for_status()
    return r.content


def cmd_stations(root: Path) -> None:
    import requests
    out = root / "data" / "processed" / "EX05" / "tdx"
    out.mkdir(parents=True, exist_ok=True)
    cid, sec = os.environ.get("TDX_CLIENT_ID"), os.environ.get("TDX_CLIENT_SECRET")
    if not cid or not sec:
        raise SystemExit("請先設定環境變數 TDX_CLIENT_ID、TDX_CLIENT_SECRET(不要寫進任何檔案)")
    tok = requests.post("https://tdx.transportdata.tw/auth/realms/TDXConnect/protocol/openid-connect/token",
                        data={"grant_type": "client_credentials", "client_id": cid, "client_secret": sec},
                        timeout=60).json()["access_token"]
    for op in LINE_RULES:
        # 分析只用 Station(點位);StationOfLine(路線站序)只供核對，下載失敗不停止
        for kind in ("Station", "StationOfLine"):
            p = out / f"{kind}_{op}.json"
            try:
                p.write_bytes(tdx_get(f"https://tdx.transportdata.tw/api/basic/v2/Rail/Metro/{kind}/{op}?%24format=JSON", tok))
            except requests.HTTPError as e:
                if kind == "Station":
                    raise
                print(f"警告:{p.name} 下載失敗({e}),分析不需要這個檔案")
    cmd_tdxlog(root)
    st = stations_table(root)
    print(st.groupby("line").size().to_string())
    print(f"納入路線的車站點位 {len(st)} 個；下載紀錄見 {out / '下載紀錄.csv'}")


def cmd_tdxlog(root: Path) -> None:
    """依已下載的 TDX 檔案寫下載紀錄(下載日期 = 檔案修改日期)。"""
    out = root / "data" / "processed" / "EX05" / "tdx"
    log = pd.DataFrame([{"檔案": p.name, "下載日期": dt.date.fromtimestamp(p.stat().st_mtime).isoformat(),
                         "SHA-256": sha256(p)} for p in sorted(out.glob("*.json"))])
    log.to_csv(out / "下載紀錄.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(log.to_string(index=False))


def stations_table(root: Path) -> pd.DataFrame:
    """TDX 原始 JSON → 納入路線的車站點位(未依啟用日期篩選)。"""
    tdx = root / "data" / "processed" / "EX05" / "tdx"
    rows = []
    for op, rule in LINE_RULES.items():
        for s in json.loads((tdx / f"Station_{op}.json").read_text(encoding="utf-8")):
            sid = s["StationID"]
            if not rule.match(sid):
                continue
            pos = s["StationPosition"]
            rows.append({"operator": op, "station_id": sid, "name": s["StationName"]["Zh_tw"],
                         "line": LINE_NAME[re.match(r"^[A-Z]+", sid).group(0)],
                         "lon": float(pos["PositionLon"]), "lat": float(pos["PositionLat"])})
    st = pd.DataFrame(rows).drop_duplicates(["operator", "station_id"]).reset_index(drop=True)
    st["x"], st["y"] = to_twd97(st.lon, st.lat)
    return st


def build_station_file(root: Path) -> pd.DataFrame:
    """合併人工啟用日期清單，只留 115/09/30 以前啟用的點位，寫 data/processed/mrt_stations.csv。"""
    st = stations_table(root)
    od = pd.read_csv(root / "analysis" / "extra_analysis" / "EX05" / "mrt_open_dates.csv", dtype=str, comment="#")
    m = st.merge(od[["station_id", "open_date"]], on="station_id", how="left")
    miss = m[m.open_date.isna()].station_id.tolist()
    assert not miss, f"mrt_open_dates.csv 缺少這些車站:{miss}"
    m = m[m.open_date <= OPEN_CUTOFF].reset_index(drop=True)
    m.to_csv(root / "data" / "processed" / "mrt_stations.csv", index=False, encoding="utf-8", lineterminator="\n")
    return m


# ---------------------------------------------------------------- merge
# 比對等級對照：依 analysis/extra_analysis/EX05/比對等級對照.md(在合併任何價格資料前 commit)。
# 看到 TGOS 第一批成果檔的實際欄位後填入；未填之前 merge 會停止。
LEVEL_COL: str | None = None
X_COL: str | None = None
Y_COL: str | None = None
COORD_CRS: str | None = None          # "EPSG:4326" 或 "EPSG:3826"
SUCCESS_LEVELS: set[str] = set()


def cmd_merge(root: Path) -> None:
    if LEVEL_COL is None:
        raise SystemExit("尚未依 比對等級對照.md 設定 LEVEL_COL 等常數，停止")
    ex = root / "data" / "processed" / "EX05"
    idx = pd.read_csv(ex / "upload_index.csv", dtype=str)
    files = sorted((ex / "tgos_result").glob("*.csv"))
    assert files, "data/processed/EX05/tgos_result/ 沒有成果檔"
    res = pd.concat([read_result(f) for f in files], ignore_index=True)
    res = res.drop_duplicates("id", keep="last")
    m = idx.merge(res, on="id", how="left")
    m["level"] = m[LEVEL_COL].fillna("(未回傳)")
    m["success"] = m["level"].isin(SUCCESS_LEVELS) & m[X_COL].notna() & m[Y_COL].notna()
    x, y = pd.to_numeric(m[X_COL], errors="coerce"), pd.to_numeric(m[Y_COL], errors="coerce")
    if COORD_CRS == "EPSG:4326":
        x, y = to_twd97(x, y)
    m["x"], m["y"] = np.where(m.success, x, np.nan), np.where(m.success, y, np.nan)
    out = m[["building_id", "x", "y", "level", "success"]]
    out.to_csv(root / "data" / "processed" / "geocode.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"已上傳 {len(idx)} 個建物，回傳 {int(m[LEVEL_COL].notna().sum())} 個，成功 {int(m.success.sum())} 個")
    print(m["level"].value_counts().to_string())


def read_result(f: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp950"):
        try:
            return pd.read_csv(f, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"無法讀取 {f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "stations", "tdxlog", "merge"])
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    r = Path(a.root)
    {"upload": cmd_upload, "stations": cmd_stations, "tdxlog": cmd_tdxlog, "merge": cmd_merge}[a.cmd](r)
