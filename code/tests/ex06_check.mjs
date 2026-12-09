// 依據 plan/extra_analysis/EX06_估價器網站/v2.md(tag: EX06-v2-locked)第 6.6 節;
// 「影響估價的因素」的檢查依據 v4.md(tag: EX06-v4-locked)第 6.8 節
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
const { parseModel, derive, rfVector, predictRF, predictReg, explain } =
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
];

// ---------------------------------------------------------------- v4 第 6.8 節
const refj = JSON.parse(readFileSync(join(root, "docs/estimator/reference.json"), "utf8"));
const groups = refj.groups;
const cc = readFileSync(join(root, "data/processed/EX06/contrib_check.csv"), "utf8").trim().split("\n");
const ccHead = cc[0].split(",");
const ccRows = cc.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [ccHead[i], v])));
const refOf = (d) => ({ ...refj.districts[d], quarter: meta.quarter });
let c1 = 0, c3bad = 0, c3n = 0, c4 = 0, c4label = 0, c4labelMismatch = 0;
for (let i = 0; i < ccRows.length; i++) {
  const v = lines[i + 1].split(",");
  const row = Object.fromEntries(head.map((h, j) => [h, v[j]]));
  const raw = { ...Object.fromEntries(RAW.map((c) => [c, row[c]])), quarter: meta.quarter };
  const e = explain(raw, refOf(raw.district), groups, model, meta);
  for (const k of ["rf", "reg"]) {
    const tot = e.rows.reduce((a, r) => a + r[k], 0) + e.inter[k];
    c1 = Math.max(c1, Math.abs(tot - (e.x[k] - e.xr[k])));
  }
  for (const r of e.rows) if (r.same) { c3n++; if (r.rf !== 0 || r.reg !== 0) c3bad++; }
  const py = ccRows[i];
  c4 = Math.max(c4, Math.abs(e.x.reg - Number(py.reg_x)), Math.abs(e.xr.reg - Number(py.reg_ref)),
    ...e.rows.map((r, g) => Math.abs(r.reg - Number(py[`reg_g${g}`]))));
  const pyLab = py.reg_label === "" ? null : Number(py.reg_label);
  if ((pyLab === null) !== (e.label === null)) c4labelMismatch++;
  else if (pyLab !== null) c4label = Math.max(c4label, Math.abs(pyLab - e.label));
}
// 第 2 項：輸入等於典型房子
let c2 = 0;
for (const d of meta.districts) {
  const e = explain(refOf(d), refOf(d), groups, model, meta);
  c2 = Math.max(c2, ...e.rows.flatMap((r) => [Math.abs(r.rf), Math.abs(r.reg)]), Math.abs(e.inter.rf), Math.abs(e.inter.reg));
}
// 第 3 項(另一半)：「和典型房子相同」依輸入判斷
let c3flag = 0;
for (const d of meta.districts) {
  const r0 = refOf(d);
  const e = explain({ ...r0, age: Number(r0.age) + 1 }, r0, groups, model, meta);
  for (const r of e.rows) if (r.same !== (r.name !== "屋齡")) c3flag++;
}
// 第 4 項：「4」標籤列的兩個情況
const d4 = meta.districts.find((d) => refj.districts[d].floor === 4 && refj.districts[d].total_floors >= 5);
const caseA = explain({ ...refOf(d4), age: Number(refj.districts[d4].age) + 5 }, refOf(d4), groups, model, meta).label;
const caseB = explain({ ...refOf(d4), floor: 3 }, refOf(d4), groups, model, meta).label;
const okA = caseA === null, okB = caseB !== null && caseB < 0;
// 第 5 項:reference.json
const refOk = Object.keys(refj.districts).length === meta.districts.length && meta.districts.every((d) => {
  const r = refj.districts[d];
  return r && r.district === d && r.floor >= 1 && r.floor <= r.total_floors &&
    r.combo_n === (meta.combo_counts[`${r.btype}|${r.elevator}|${r.total_floors}`] ?? 0);
});

const v4 = [
  ["1. 加總恆等式(兩個模型，萬元/坪)", c1 < 1e-9, `最大絕對差 ${c1.toExponential(2)}(< 1e-9)`],
  ["2. 輸入等於典型房子時全部為 0(37 區)", c2 === 0, `最大絕對值 ${c2.toExponential(2)}`],
  ["3. 輸入相同的組影響為 0;「和典型房子相同」依輸入判斷", c3bad === 0 && c3flag === 0, `相同的組 ${c3n} 個，非 0 的 ${c3bad} 個；旗標錯誤 ${c3flag} 個`],
  ["4. 迴歸各組影響和 Python 一致", c4 < 1e-9, `最大絕對差 ${c4.toExponential(2)}(< 1e-9)`],
  ["4. 迴歸「4」標籤列和 Python 一致", c4labelMismatch === 0 && c4label < 1e-9, `顯示與否不一致 ${c4labelMismatch} 列；最大絕對差 ${c4label.toExponential(2)}`],
  ["4. (a) 輸入 4 樓、典型 4 樓 → 不顯示", okA, `${d4.slice(2)}:${caseA === null ? "不顯示" : caseA}`],
  ["4. (b) 輸入 3 樓、典型 4 樓 → 顯示且為負", okB, `${d4.slice(2)}:${caseB?.toFixed(4)} 萬元/坪`],
  ["5. reference.json 37 區齊全、樓層 ≤ 總樓層、組合筆數和 meta 一致", refOk, refOk ? "是" : "否"],
];
const okV4 = v4.every((r) => r[1]);
md.push("## v4:影響估價的因素(6.8)", "",
  `- 計畫:${refj.plan};輸入為確認樣本的前 ${ccRows.length} 列，季別一律 ${meta.quarter}`, "",
  "| 檢查 | 結果 | 說明 |", "|---|---|---|",
  ...v4.map(([a, ok, b]) => `| ${a} | ${ok ? "通過" : "**不通過**"} | ${b} |`), "",
  `**結論:${okCols && okPred && okV4 ? "通過，可以發布網站" : "不通過，不發布網站"}**`, "");

writeFileSync(join(root, "analysis/extra_analysis/EX06/一致性檢查.md"), md.join("\n"));
console.log(md.slice(-16).join("\n"));
process.exit(okCols && okPred && okV4 ? 0 : 1);
