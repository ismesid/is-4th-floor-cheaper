# 依據 plan/extra_analysis/EX05_經緯度與捷運距離/v3.md(tag: EX05-v3-locked)第 3 節
"""EX05 地理編碼：產生 TGOS 上傳檔、下載捷運站點位、合併 TGOS 比對結果。

這支程式**不讀取任何價格欄位**(只讀 building_id、split、main、cov_complete、city、bgroup)。

用法:
    python code/extra_analysis/ex05_geocode.py upload            # 產生 TGOS 批次上傳檔
    python code/extra_analysis/ex05_geocode.py stations          # 下載 TDX 捷運站點位(需環境變數 TDX_CLIENT_ID、TDX_CLIENT_SECRET)
    python code/extra_analysis/ex05_geocode.py tdxlog            # 依已下載的 TDX 檔案補寫下載紀錄
    python code/extra_analysis/ex05_geocode.py mrt               # 合併啟用日期清單 → data/processed/mrt_stations.csv
    python code/extra_analysis/ex05_geocode.py merge             # 合併 TGOS 比對結果 → data/processed/geocode.csv、比對等級對照.md
    共同選項:--root 路徑(預設為 repo 根目錄；測試時指向假資料的暫存資料夾)

檔案位置(都在 data/,不上 GitHub):
    data/processed/EX05/tgos_upload/batch_01.csv …   上傳檔(id,Address,Response_Address,Response_X,Response_Y;照 TGOS 範本)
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


def cmd_mrt(root: Path) -> None:
    m = build_station_file(root)
    print(m.groupby("line").size().to_string())
    print(f"115/09/30 以前啟用的車站點位 {len(m)} 個 → data/processed/mrt_stations.csv")


# ---------------------------------------------------------------- merge
# 比對等級對照(v3 第 3.1 節)。TGOS 批次比對的成果檔只有 id、Address、Response_Address、Response_X、Response_Y,
# 不回傳比對等級，所以由程式比較「回傳門牌」與「輸入地址」判定等級。規則寫在 LEVEL_RULES,
# merge 會把規則、TGOS 參數與各等級筆數寫成 analysis/extra_analysis/EX05/比對等級對照.md(合併價格資料前 commit)。
COORD_CRS = "EPSG:3826"               # TGOS 上傳時選 EPSG:3826(TWD97TM121),回傳 X、Y 即 TWD97 公尺
NEAR_MAX = 10                         # 門牌號近似：主號相差 ≤ 10(與 TGOS「誤差範圍 10 號」一致)
LV_EXACT, LV_NEAR = "門牌完全比對", "門牌號近似比對"
LV_NOTFOUND, LV_PENDING = "失敗:TGOS 找不到門牌", "失敗:尚未取得比對結果"
LV_DIST, LV_ROAD, LV_FAR = "失敗:行政區不同或無法判斷", "失敗:路段/巷/弄不同(含只到路段)", f"失敗:門牌號相差超過 {NEAR_MAX} 號"
SUCCESS_LEVELS = {LV_EXACT, LV_NEAR}
TGOS_SETTINGS = [
    "坐標系統:EPSG:3826(TWD97TM121)",
    "比對方式：允許模糊比對",
    "比對機制：不分單雙號",
    f"誤差範圍:{NEAR_MAX} 號",
    "比對鎖定：縣市、鄉鎮市區、路段(不鎖定村里、巷弄)",
    "忽略搜尋：比對不到時可忽略村里、鄰再次搜尋(兩項都勾)",
    "多筆回傳限制:1 筆",
    "舊有門牌：一併查詢舊門牌資料",
]
LEVEL_RULES = [
    "比較前兩邊都做同樣的正規化(只為了比較，不改變上傳的地址):"
    "「台」→「臺」;異體字 峯→峰、舘→館、温→溫;全形數字→半形;「－」「-」→「之」;"
    "巷、弄、號前的中文數字(一～九十九)→阿拉伯數字;「N號之M」視同「N之M號」;結尾沒有「號」字視同有。",
    "回傳門牌在行政區後面會加上「○○里○鄰」,比較前去掉；回傳門牌結尾若有「○樓」也去掉。輸入地址若有「○○里○鄰」同樣去掉。",
    "地址拆成「縣市行政區」「路段巷弄(號碼之前的全部文字)」「主號」「附號(之 N、特)」四部分。",
    f"**{LV_EXACT}**:四部分全部相同。",
    f"**{LV_NEAR}**:縣市行政區、路段巷弄相同，主號相差 ≤ {NEAR_MAX} 號(或主號相同、只有附號不同)。",
    f"**{LV_DIST}**:回傳的縣市行政區和輸入不同，或輸入地址沒有縣市行政區。",
    f"**{LV_ROAD}**:路段巷弄文字不同(例如換了段、少了弄、多了社區名稱、輸入只有路名沒有號碼)。這包含 v3 所說「只比對到路段層級」。",
    f"**{LV_FAR}**:路段巷弄相同，但主號相差超過 {NEAR_MAX} 號。",
    f"**{LV_NOTFOUND}**:TGOS 回傳「找不到指定的門牌地址。」或沒有座標。",
    f"**{LV_PENDING}**:還沒有成果檔(批次未上傳或超過每日筆數限制)。",
    f"只有 **{LV_EXACT}**、**{LV_NEAR}** 算比對成功(v3 第 3.1 節);其他全部算失敗，不使用座標。",
]
_VAR = str.maketrans({"台": "臺", "峯": "峰", "舘": "館", "温": "溫", "－": "之", "-": "之",
                      **{chr(0xFF10 + i): str(i) for i in range(10)}})
_CN = {c: i + 1 for i, c in enumerate("一二三四五六七八九")}
_CITY = re.compile(r"^(臺北市|新北市)..區")
_VIL = re.compile(r"^.{1,4}?里\d+鄰")
_TAIL = re.compile(r"^(?P<pre>.*?)(?P<sp>特)?(?P<no>\d+)(?P<sub>之\d+)?號?(?P<sub2>之\d+)?$")


def _cn2num(s: str) -> str:
    def f(m):
        t = m.group(1)
        if t == "十":
            return "10"
        if "十" in t:
            a, b = t.split("十")
            return str((_CN.get(a, 1)) * 10 + _CN.get(b, 0))
        return str(_CN[t])
    return re.sub(r"(?<![一二三四五六七八九十])([一二三四五六七八九十]{1,3})(?=[巷弄號])", f, s)


def addr_parts(a: str, resp: bool) -> tuple[str | None, str, int | None, str]:
    """地址 → (縣市行政區, 路段巷弄, 主號, 附號)。"""
    a = _cn2num(str(a).translate(_VAR).strip())
    m = _CITY.match(a)
    if not m:
        return None, a, None, ""
    dist, rest = m.group(0), a[m.end():]
    v = _VIL.match(rest)
    if v:
        rest = rest[v.end():]
    if resp:
        rest = re.sub(r"\d+樓.*$", "", rest)
    t = _TAIL.match(rest)
    if not t:
        return dist, rest, None, ""
    return dist, t["pre"], int(t["no"]), (t["sp"] or "") + (t["sub"] or t["sub2"] or "")


def match_level(addr: str, resp: str, has_xy: bool) -> str:
    if not has_xy:
        return LV_NOTFOUND
    di, pi, ni, si = addr_parts(addr, False)
    dr, pr, nr, sr = addr_parts(resp, True)
    if di is None or di != dr:
        return LV_DIST
    if pi != pr or ni is None or nr is None:
        return LV_ROAD
    if ni == nr and si == sr:
        return LV_EXACT
    return LV_NEAR if abs(ni - nr) <= NEAR_MAX else LV_FAR


def read_results(ex: Path) -> tuple[pd.DataFrame, list[str]]:
    """讀 tgos_result/ 所有成果檔。同一 id 有多份結果時(重跑、測試檔),用有座標的那一份；有座標的結果彼此必須相同。"""
    files = sorted((ex / "tgos_result").glob("*.csv"))
    assert files, "data/processed/EX05/tgos_result/ 沒有成果檔"
    res = pd.concat([read_result(f).assign(_file=f.name) for f in files], ignore_index=True)
    assert set(UPLOAD_COLS) <= set(res.columns), f"成果檔欄位不符:{list(res.columns)}"
    res = res.fillna("")
    res["_xy"] = (res.Response_X != "") & (res.Response_Y != "")
    ok = res[res._xy]
    conflict = ok.groupby("id")[["Response_X", "Response_Y"]].nunique().max(axis=1)
    assert (conflict <= 1).all(), f"同一 id 的成功結果座標不一致:{conflict[conflict > 1].index.tolist()[:10]}"
    # 優先順序：有座標 > 有比對結果(找不到門牌)> 超過每日筆數限制(視同未比對)
    res["_rank"] = np.where(res._xy, 2, np.where(res.Response_Address.str.startswith("已超過"), 0, 1))
    res = res.sort_values(["id", "_rank"], kind="mergesort").drop_duplicates("id", keep="last")
    return res, [f.name for f in files]


def cmd_merge(root: Path) -> None:
    ex = root / "data" / "processed" / "EX05"
    idx = pd.read_csv(ex / "upload_index.csv", dtype=str, keep_default_na=False)
    res, files = read_results(ex)
    m = idx.merge(res[["id", "Response_Address", "Response_X", "Response_Y", "_xy"]], on="id", how="left")
    m["_xy"] = m["_xy"].fillna(False).astype(bool)
    got = m.Response_Address.notna() & ~m.Response_Address.fillna("").str.startswith("已超過")
    m["level"] = [match_level(a, r, xy) if g else LV_PENDING
                  for a, r, xy, g in zip(m.Address, m.Response_Address.fillna(""), m._xy, got)]
    m["success"] = m.level.isin(SUCCESS_LEVELS)
    x, y = pd.to_numeric(m.Response_X, errors="coerce"), pd.to_numeric(m.Response_Y, errors="coerce")
    if COORD_CRS == "EPSG:4326":
        x, y = to_twd97(x, y)
    m["x"], m["y"] = np.where(m.success, x, np.nan), np.where(m.success, y, np.nan)
    m[["building_id", "x", "y", "level", "success"]].to_csv(
        root / "data" / "processed" / "geocode.csv", index=False, encoding="utf-8", lineterminator="\n")
    write_level_md(root, m, files)
    print(m.level.value_counts().to_string())
    print(f"建物 {len(m)} 個，成功 {int(m.success.sum())} 個；尚未取得結果 {int((m.level == LV_PENDING).sum())} 個")


def write_level_md(root: Path, m: pd.DataFrame, files: list[str]) -> None:
    out = root / "analysis" / "extra_analysis" / "EX05"
    out.mkdir(parents=True, exist_ok=True)
    order = [LV_EXACT, LV_NEAR, LV_DIST, LV_ROAD, LV_FAR, LV_NOTFOUND, LV_PENDING]
    cnt = m.level.value_counts().reindex(order, fill_value=0)
    tb = m.assign(b=m.batch.astype(int)).pivot_table(index="b", columns="level", values="id", aggfunc="size",
                                                     fill_value=0).reindex(columns=order, fill_value=0)
    md = ["# EX05 比對等級對照", "",
          f"- 計畫:{PLAN} 第 3.1 節", f"- 程式:{SCRIPT}(`merge`)",
          f"- 執行時間:{dt.datetime.now():%Y-%m-%d %H:%M:%S}",
          f"- 樣本：確認樣本與探索樣本的全部建物 {len(m)} 個(只用地址，**不含任何價格欄位**)",
          f"- 成果檔:{'、'.join(files)}", "",
          "## TGOS 批次比對參數(看到任何比對結果之前決定，各批相同)", ""]
    md += [f"- {s}" for s in TGOS_SETTINGS]
    md += ["- 例外：第 1 批第一次上傳時誤勾「鎖定巷弄」,沒有「弄」的地址全部失敗；失敗的部分改用上面的參數重跑"
           "(`batch_01_retry`)。第一次成功的部分都是門牌完全比對，不受模糊比對參數影響。", "",
           "TGOS 成果檔沒有「比對等級」欄位，只回傳比對到的門牌與座標。因此由程式比較回傳門牌與輸入地址判定等級。", "",
           "## 等級規則", ""]
    md += [f"{i}. {s}" for i, s in enumerate(LEVEL_RULES, 1)]
    md += ["", "## 各等級建物數", "", "| 等級 | 成功 | 建物數 |", "|---|---|---|"]
    md += [f"| {k} | {'是' if k in SUCCESS_LEVELS else '否'} | {v} |" for k, v in cnt.items()]
    md += [f"| 合計 | | {len(m)} |", "", "## 各批次", "",
           "| 批次 | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    md += [f"| {b} | " + " | ".join(str(int(v)) for v in r) + " |" for b, r in tb.iterrows()]
    md += ["", "## 各等級舉例(每類最多 5 個，依 id 排序)", "", "| 等級 | 輸入地址 | 回傳門牌 |", "|---|---|---|"]
    for k in order:
        if k in (LV_EXACT, LV_PENDING):
            continue
        for _, r in m[m.level == k].sort_values("id").head(5).iterrows():
            md.append(f"| {k} | {r.Address} | {r.Response_Address} |")
    (out / "比對等級對照.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def read_result(f: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp950"):
        try:
            return pd.read_csv(f, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"無法讀取 {f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "stations", "tdxlog", "mrt", "merge"])
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    r = Path(a.root)
    {"upload": cmd_upload, "stations": cmd_stations, "tdxlog": cmd_tdxlog, "mrt": cmd_mrt, "merge": cmd_merge}[a.cmd](r)
