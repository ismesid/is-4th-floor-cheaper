// 依據 plan/extra_analysis/EX06_估價器網站/v2.md(tag: EX06-v2-locked)第 6.6 節
// 一致性檢查：只給網站 JS 表單上的原始欄位，由 docs/estimator/rf.js 算衍生欄位與預測，
// 和 Python(ex06_export.py 寫出的 data/processed/EX06/check.csv)逐欄、逐筆比較。
//
// 用法:node code/tests/ex06_check.mjs [repo 根目錄]
// 產出:analysis/extra_analysis/EX06/一致性檢查.md;不通過時 exit code 1。
import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = resolve(process.argv[2] ?? ".");
const { parseModel, derive, rfVector, predictRF, predictReg } =
  await import(pathToFileURL(join(root, "docs/estimator/rf.js")).href);

const meta = JSON.parse(readFileSync(join(root, "docs/estimator/meta.json"), "utf8"));
const model = parseModel(new Uint8Array(gunzipSync(readFileSync(join(root, "docs/estimator/model.bin.gz")))));
const lines = readFileSync(join(root, "data/processed/EX06/check.csv"), "utf8").trim().split("\n");
const head = lines[0].split(",");
const RAW = ["district", "btype", "elevator", "floor", "total_floors", "age", "area_ping", "rooms", "has_mgmt",
  "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish", "quarter"];
const INT_COLS = new Set(["floor", "total_floors", "rooms", "top", "f1", "f2", "f4", "elevator", "tower", "has_mgmt",
  "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish", "floor_c", "floor_c2", "elev_floor_c",
  "elev_floor_c2", "elev_top"]);

const colMax = {};   // 衍生欄位最大差
let maxRF = 0, maxReg = 0, nRows = 0;
for (const line of lines.slice(1)) {
  const v = line.split(",");
  const row = Object.fromEntries(head.map((h, i) => [h, v[i]]));
  const raw = Object.fromEntries(RAW.map((c) => [c, row[c]]));
  const d = derive(raw, meta);
  for (const h of head) {
    const m = h.match(/^(rf|reg)_(.+)$/);
    if (!m) continue;
    const diff = Math.abs(d[m[2]] - Number(row[h]));
    colMax[h] = Math.max(colMax[h] ?? 0, Number.isNaN(diff) ? Infinity : diff);
  }
  maxRF = Math.max(maxRF, Math.abs(predictRF(model, rfVector(d, meta)) - Number(row.pred_rf)));
  maxReg = Math.max(maxReg, Math.abs(predictReg(d, meta) - Number(row.pred_reg)));
  nRows++;
}

const colRows = Object.entries(colMax).map(([h, m]) => {
  const name = h.replace(/^(rf|reg)_/, "");
  const ok = INT_COLS.has(name) ? m === 0 : m < 1e-12;
  return { h, m, ok, rule: INT_COLS.has(name) ? "完全相同" : "< 1e-12" };
});
const okCols = colRows.every((r) => r.ok);
const okPred = maxRF < 1e-9 && maxReg < 1e-9;
const md = [
  "# EX06 一致性檢查", "",
  `- 計畫:${meta.plan}`, "- 程式:code/tests/ex06_check.mjs(網站預測程式:docs/estimator/rf.js)",
  `- 執行時間:${new Date().toLocaleString("sv-SE", { timeZone: "Asia/Taipei" })}`,
  `- 樣本:${meta.provenance.find((x) => x.startsWith("樣本")) ?? ""}(逐筆檢查 ${nRows} 筆)`, "",
  "## 衍生欄位(JS 由表單原始欄位計算 vs Python)", "",
  "| 欄位 | 最大絕對差 | 門檻 | 結果 |", "|---|---|---|---|",
  ...colRows.map((r) => `| ${r.h} | ${r.m.toExponential(2)} | ${r.rule} | ${r.ok ? "通過" : "**不通過**"} |`), "",
  "## 預測(log 尺度，門檻 < 1e-9)", "",
  `- RF:最大絕對差 ${maxRF.toExponential(2)} → ${maxRF < 1e-9 ? "通過" : "**不通過**"}`,
  `- 迴歸：最大絕對差 ${maxReg.toExponential(2)} → ${maxReg < 1e-9 ? "通過" : "**不通過**"}`, "",
  `**結論:${okCols && okPred ? "通過，可以發布網站" : "不通過，不發布網站"}**`, "",
];
writeFileSync(join(root, "analysis/extra_analysis/EX06/一致性檢查.md"), md.join("\n"));
console.log(md.slice(-6).join("\n"));
process.exit(okCols && okPred ? 0 : 1);
