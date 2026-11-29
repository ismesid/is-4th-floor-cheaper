# 依據 plan/extra_analysis/EX03_探索性樓層輪廓/v4.md(tag: EX03-v4-locked)第 6 節第 5 項
"""EX03 試跑：在只含 explore.csv 的暫存複本中執行各計畫程式，只記錄狀態、時間與筆數。

不記錄、不顯示任何估計值；跑完刪除暫存複本。
用法:python code/extra_analysis/ex03_dryrun.py
"""
from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "analysis" / "extra_analysis" / "EX03" / "探索" / "試跑紀錄.md"
PLAN = "plan/extra_analysis/EX03_探索性樓層輪廓/v4.md(tag EX03-v4-locked)"
STEPS = [
    ("IN01", "code/inclass_analysis/in01_ttest.py", [], "analysis/inclass_analysis/IN01/結果.md"),
    ("IN02", "code/inclass_analysis/in02_anova.py", [], "analysis/inclass_analysis/IN02/結果.md"),
    ("IN03", "code/inclass_analysis/in03_regression.py", [], "analysis/inclass_analysis/IN03/結果.md"),
    ("primary_hypotheses", "code/inclass_analysis/primary_hypotheses.py", [], "analysis/inclass_analysis/IN03/主要假設.md"),
    ("IN04", "code/inclass_analysis/in04_robustness.py", [], "analysis/inclass_analysis/IN04/結果.md"),
    ("EX01", "code/extra_analysis/ex01_models.py", [], "analysis/extra_analysis/EX01/結果.md"),
    ("EX02 第一階段", "code/extra_analysis/ex02_kmeans.py", ["--stage", "1"], "analysis/extra_analysis/EX02/分群.md"),
    ("EX02 第二階段", "code/extra_analysis/ex02_kmeans.py", ["--stage", "2"], "analysis/extra_analysis/EX02/結果.md"),
]
DEPENDS = {"primary_hypotheses": ["IN02", "IN03"], "IN04": ["IN02", "IN03"], "EX02 第二階段": ["EX02 第一階段"]}


def sample_line(path: Path) -> str:
    """只解析出處標註中的「樣本:」那一行，不讀其他內容。"""
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines()[:10]:
        if "樣本:" in line:
            return line.split("樣本:", 1)[1].strip()
    return ""


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ex03_dryrun_"))
    rows = []
    try:
        shutil.copytree(ROOT / "code", tmp / "code")
        (tmp / "data" / "processed").mkdir(parents=True)
        shutil.copy2(ROOT / "data" / "processed" / "explore.csv", tmp / "data" / "processed" / "explore.csv")
        (tmp / "plan").mkdir()
        shutil.copy2(ROOT / "plan" / "README.md", tmp / "plan" / "README.md")
        status = {}
        for name, script, extra, result in STEPS:
            now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
            if not (tmp / script).exists():
                status[name] = "未試跑"; rows.append(dict(name=name, 日期=now, 狀態="未試跑", 原因="程式不存在")); continue
            if "--sample" not in (tmp / script).read_text(encoding="utf-8"):
                status[name] = "未試跑"; rows.append(dict(name=name, 日期=now, 狀態="未試跑", 原因="沒有讀檔樣本參數")); continue
            bad = [d for d in DEPENDS.get(name, []) if status.get(d) != "跑完"]
            if bad:
                status[name] = "未試跑"; rows.append(dict(name=name, 日期=now, 狀態="未試跑", 原因=f"依賴失敗:{'、'.join(bad)}")); continue
            out = tmp / f"_{len(rows)}.log"
            t0 = time.time()
            with open(out, "w", encoding="utf-8") as fh:
                p = subprocess.run([sys.executable, "-X", "utf8", str(tmp / script), "--sample", "explore", *extra],
                                   cwd=tmp, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            sec = time.time() - t0
            if p.returncode == 0:
                status[name] = "跑完"
                rows.append(dict(name=name, 日期=now, 狀態="跑完", 秒=round(sec, 1), 樣本=sample_line(tmp / result)))
            else:
                status[name] = "失敗"
                last = [l for l in out.read_text(encoding="utf-8", errors="replace").splitlines() if re.match(r"\w+(Error|Exception|Exit)", l)]
                err = last[-1].split(":")[0] if last else f"exit {p.returncode}"
                loc = re.findall(r'File "([^"]+)", line (\d+)', out.read_text(encoding="utf-8", errors="replace"))
                where = f"{Path(loc[-1][0]).name}:{loc[-1][1]}" if loc else ""
                rows.append(dict(name=name, 日期=now, 狀態="失敗", 秒=round(sec, 1), 原因=f"{err} {where}"))
            if name == "EX01" and status[name] == "跑完":
                t = pd.read_csv(tmp / "analysis" / "extra_analysis" / "EX01" / "執行時間.csv")
                rows[-1].update(T_e=round(float(t.seconds.mean()), 1), n_e=int(t.n_rows.iloc[0]),
                                n_jobs=int(t.n_jobs.iloc[0]), cpu_count=int(t.cpu_count.iloc[0]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    LOG.parent.mkdir(parents=True, exist_ok=True)
    head = ["# EX03 試跑紀錄", "", f"- 計畫:{PLAN}", "- 程式:code/extra_analysis/ex03_dryrun.py",
            "- 樣本：探索樣本(暫存複本中只有 explore.csv)", "- **探索樣本，不能當結論**;只記錄狀態、時間與筆數，不記錄任何估計值", ""]
    body = LOG.read_text(encoding="utf-8").splitlines()[len(head):] if LOG.exists() else []
    lines = [f"## 試跑 {dt.datetime.now():%Y-%m-%d %H:%M}(CPU {os.cpu_count()} 核)", ""]
    for r in rows:
        if r["name"] == "EX01":
            lines.append(f"EX01 | 日期={r['日期']} | 狀態={r['狀態']} | T_e={r.get('T_e', '')} | n_e={r.get('n_e', '')} | "
                         f"n_jobs={r.get('n_jobs', '')} | cpu_count={r.get('cpu_count', '')} | T_c=由 EX01 確認樣本執行時計算")
        lines.append(f"- {r['name']}:{r['狀態']}" + (f",{r['秒']} 秒" if "秒" in r else "") +
                     (f",樣本 {r['樣本']}" if r.get("樣本") else "") + (f",原因:{r['原因']}" if r.get("原因") else ""))
    LOG.write_text("\n".join(head + body + lines + [""]), encoding="utf-8", newline="\n")
    print("試跑完成:" + "、".join(f"{r['name']} {r['狀態']}" for r in rows))


if __name__ == "__main__":
    main()
