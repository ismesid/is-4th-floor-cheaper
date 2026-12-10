// 依據 plan/extra_analysis/EX06_估價器網站/v2.md(tag: EX06-v2-locked)第 6.7 節;
// 「和同區典型房子比」依據 v6.md(tag: EX06-v6-locked)第 6.8 節
// 估價器介面。預測一律呼叫 rf.js(和一致性檢查同一份程式)。
import { explain, parseModel, predictBoth } from "./rf.js";

// 主要假設二(IN03 M5 的 f4,確認樣本)— 報告結論，固定文字
// v6 第 6.8 節：交互作用列的說明(固定文字)
const INTER_NOTE = "交互作用：這間房子和典型房子有兩個以上的條件不同時，模型中這些條件的影響會互相放大或抵銷；一次只換一組會把共同的部分重複計算，這一列就是扣回來的部分，所以可能比單一條件還大。上面各列加起來再加上這一列，才等於這間房子和典型房子的差距。迴歸的這一列只來自兩個地方：迴歸在 log 尺度相加，換成萬元/坪後各組的影響變成百分比相乘；以及電梯 × 樓層的交互作用項(電梯和樓層位置都和典型房子不同時)。";
const HP2 = { est: "+0.43%", ci: "−0.08% ~ +0.95%" };
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 1) => x == null || Number.isNaN(x) ? "—" : x.toLocaleString("zh-TW", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(2)}%`;
let model, meta, refj;
const sgn = (x) => (Math.abs(x) < 0.05 ? "0.0" : `${x > 0 ? "+" : "−"}${fmt(Math.abs(x))}`);

async function fetchProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}:${res.status}`);
  const total = Number(res.headers.get("Content-Length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    onProgress(got, total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  return buf;
}

async function gunzip(bytes) {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;   // 伺服器已解壓縮
  const ds = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(ds).arrayBuffer());
}

async function init() {
  [meta, refj] = await Promise.all(["meta.json", "reference.json"].map(async (u) => (await fetch(u)).json()));
  const sel = document.querySelector("[name=district]");
  for (const [city, pre] of [["臺北市", "A|"], ["新北市", "F|"]]) {
    const g = document.createElement("optgroup"); g.label = city;
    for (const d of meta.districts.filter((x) => x.startsWith(pre))) {
      const o = document.createElement("option"); o.value = d; o.textContent = d.slice(2); g.append(o);
    }
    sel.append(g);
  }
  sel.value = meta.districts.includes("A|大安區") ? "A|大安區" : meta.districts[0];
  $("prov").innerHTML = [...meta.provenance, `典型房子:${refj.script}(${refj.plan})`, `網站預測程式:docs/estimator/rf.js、app.js`]
    .map((x) => `<li>${x}</li>`).join("");
  const raw = await fetchProgress("model.bin.gz", (g, t) => {
    $("status").textContent = `模型載入中… ${(g / 2 ** 20).toFixed(1)}${t ? ` / ${(t / 2 ** 20).toFixed(1)}` : ""} MB`;
  });
  model = parseModel(await gunzip(raw));
  $("status").textContent = `模型已載入(Random Forest ${meta.rf.n_estimators} 棵樹)。`;
  $("go").disabled = false;
  if (location.hash === "#demo") estimate();   // 截圖檢查用：自動估價一次
}

// 建物型態改變時，電梯預設跟著改(使用者手動改過就不再動)
let elevTouched = false;
document.querySelector("[name=elevator]").addEventListener("change", () => { elevTouched = true; });
document.querySelector("[name=btype]").addEventListener("change", (e) => {
  if (!elevTouched) document.querySelector("[name=elevator]").checked = e.target.value !== "公寓";
});

function readForm() {
  const f = new FormData($("form"));
  const raw = Object.fromEntries(["district", "btype", "floor", "total_floors", "age", "area_ping", "rooms"]
    .map((k) => [k, f.get(k)]));
  for (const k of ["elevator", "has_mgmt", "has_park", "has_roof_ext", "has_mezz", "has_other_ext", "has_furnish"])
    raw[k] = f.get(k) === "on" ? 1 : 0;
  raw.quarter = meta.quarter;
  return raw;
}

function warnings(raw) {
  const w = [];
  const names = { age: "屋齡", area_ping: "坪數", total_floors: "總樓層", rooms: "房數", floor: "樓層" };
  for (const [k, [lo, hi]] of Object.entries(meta.ranges)) {
    const v = Number(raw[k]);
    if (v < lo || v > hi) w.push(`${names[k]} ${v} 超出資料範圍(${fmt(lo, 0)}–${fmt(hi, 0)}),估價可能不準。`);
  }
  const key = `${raw.btype}|${raw.elevator}|${Number(raw.total_floors)}`;
  if ((meta.combo_counts[key] ?? 0) < meta.combo_min)
    w.push(`資料中很少「${raw.btype}、${raw.elevator ? "有" : "無"}電梯、總樓層 ${raw.total_floors}」這種組合(${meta.combo_counts[key] ?? 0} 筆),估價可能不準。`);
  return w;
}

function estimate(ev) {
  ev?.preventDefault();
  const raw = readForm();
  const floor = Number(raw.floor), tf = Number(raw.total_floors), area = Number(raw.area_ping);
  if (!(floor >= 1 && tf >= 1 && floor <= tf)) {
    $("result").hidden = false;
    $("warns").innerHTML = `<p class="warn">樓層必須介於 1 和總樓層之間。</p>`;
    return;
  }
  const p = predictBoth(raw, model, meta);
  const rf = Math.exp(p.rf), reg = Math.exp(p.reg);
  const [qlo, qhi] = meta.interval.q[raw.btype];
  $("result").hidden = false;
  $("qnote").textContent = `(以 ${meta.quarter.replace("Q", " 年第 ")} 季的行情估計)`;
  $("warns").innerHTML = warnings(raw).map((x) => `<p class="warn">${x}</p>`).join("");
  $("rf-ping").textContent = fmt(rf);
  $("rf-total").textContent = fmt(rf * area, 0);
  $("rf-int").textContent = `${fmt(rf * qlo)} – ${fmt(rf * qhi)} 萬元/坪`;
  $("rf-int-total").textContent = `總價 ${fmt(rf * qlo * area, 0)} – ${fmt(rf * qhi * area, 0)} 萬元;條件相近的房子，約 8 成的成交單價落在這個範圍`;
  $("reg-ping").textContent = fmt(reg);
  $("reg-total").textContent = fmt(reg * area, 0);
  $("err-note").innerHTML =
    `交叉驗證的平均誤差(MAPE):Random Forest 約 ${(meta.rf.mape * 100).toFixed(1)}%、迴歸 ${meta.reg.mape == null ? "—" : (meta.reg.mape * 100).toFixed(1)}%;` +
    `RMSE:${fmt(meta.rf.rmse, 2)}、${fmt(meta.reg.rmse, 2)} 萬元/坪。RF 的誤差較小，所以以 RF 為主要估價。` +
    `總價不含車位價格。` +
    `準確度以沒有參與訓練的資料評估；若查詢的物件本身是 112 年第 4 季至 115 年第 3 季已成交、在訓練資料中的交易，估價會偏向其成交價，看起來會比實際準確。`;
  explainCard(raw);
  fourFloor(raw, rf, reg, tf, floor);
  floorChart(raw, tf, floor);
}

function fourFloor(raw, rf, reg, tf, floor) {
  const body = $("four-body");
  const fixed = `<p class="note">報告的結論：控制屋齡、電梯、行政區等條件後,4 樓本身的平均價差是 ${HP2.est}(95% CI ${HP2.ci}),在 ±2% 內(主要假設二)。只比較 7 層以上大樓的 3、4、5 樓時(主要假設一),資料不足以判斷有沒有 4 樓的小凹陷。</p>`;
  if (tf < 4 || floor === 4) {
    body.innerHTML = `<p>${floor === 4 ? "這間房子就在 4 樓。" : "總樓層不到 4 樓，無法換成 4 樓。"}</p>${fixed}`;
    return;
  }
  const r4 = { ...raw, floor: 4 };
  const p4 = predictBoth(r4, model, meta);
  const dRF = Math.exp(p4.rf) / rf - 1, dReg = Math.exp(p4.reg) / reg - 1;
  const p40 = predictBoth({ ...r4, f4_override: 0 }, model, meta);
  const posPart = Math.exp(p40.reg) / reg - 1;
  const labelPart = Math.exp(meta.reg.numeric.f4) - 1;
  const text = Math.abs(dRF) < 0.02
    ? "模型估計的價差小於 2%。"
    : "這個價差在模型中來自樓層位置的不同(例如無電梯要爬樓梯、頂樓、1 樓)。報告控制條件後,4 樓本身的平均價差在 ±2% 內。";
  body.innerHTML = `
    <p>其他條件不變，從 ${floor} 樓換成 4 樓:</p>
    <table>
      <tr><th>模型</th><th>換成 4 樓的價差</th><th>4 樓的每坪估價</th></tr>
      <tr><td><span class="swatch" style="background:var(--series-1)"></span> Random Forest</td><td>${pct(dRF)}</td><td>${fmt(Math.exp(p4.rf))} 萬元</td></tr>
      <tr><td><span class="swatch" style="background:var(--series-2)"></span> 迴歸</td><td>${pct(dReg)}</td><td>${fmt(Math.exp(p4.reg))} 萬元</td></tr>
    </table>
    <p><strong>${text}</strong></p>
    <p>迴歸的拆解：樓層位置的部分 ${pct(posPart)};「4」這個標籤的部分 ${pct(labelPart)}(每間房子都相同，就是主要假設二的估計)。</p>
    <p class="hint">Random Forest 沒有把「4 這個數字」和「樓層高低」分開的方法(資料中 4 樓標籤和樓層 4 完全重疊),所以不做拆解。模型的價差是單一物件的預測差，沒有信賴區間，不能用來判斷 4 樓是否顯著比較便宜。</p>
    ${fixed}`;
}

function floorChart(raw, tf, cur) {
  const top = Math.min(tf, 30);
  const rows = [];
  for (let k = 1; k <= top; k++) {
    const p = predictBoth({ ...raw, floor: k }, model, meta);
    rows.push({ k, rf: Math.exp(p.rf), reg: Math.exp(p.reg) });
  }
  $("chart-note").textContent = (tf > 30 ? `總樓層 ${tf} 層，圖只畫到 30 樓。` : "") +
    "其他條件不變，只改樓層(連帶更新是否頂樓、相對高度)。";
  $("table").innerHTML = `<table><tr><th>樓層</th><th>Random Forest(萬元/坪)</th><th>迴歸(萬元/坪)</th></tr>` +
    rows.map((r) => `<tr><td>${r.k}${r.k === cur ? "(目前)" : ""}</td><td>${fmt(r.rf)}</td><td>${fmt(r.reg)}</td></tr>`).join("") + `</table>`;

  const svg = $("chart"), W = svg.clientWidth || 800, H = 300, m = { l: 52, r: 96, t: 14, b: 34 };
  const vals = rows.flatMap((r) => [r.rf, r.reg]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.15 || hi * 0.05; lo -= pad; hi += pad;
  const x = (k) => m.l + (top === 1 ? 0.5 : (k - 1) / (top - 1)) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
  const ticks = niceTicks(lo, hi, 5);
  const step = Math.ceil(top / 15);
  let s = ticks.map((t) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}" stroke="var(--grid)"/>` +
    `<text x="${m.l - 8}" y="${y(t) + 4}" text-anchor="end">${fmt(t, t < 10 ? 1 : 0)}</text>`).join("");
  s += rows.filter((r) => (r.k - 1) % step === 0 || r.k === 4 || r.k === top)
    .map((r) => `<text x="${x(r.k)}" y="${H - m.b + 18}" text-anchor="middle">${r.k}</text>`).join("");
  s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 2}" text-anchor="middle">樓層</text>`;
  if (top >= 4) s += `<line x1="${x(4)}" x2="${x(4)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-secondary)" stroke-dasharray="3 4"/>` +
    `<text x="${x(4) + 4}" y="${m.t + 12}">4 樓</text>`;
  for (const [key, color, name] of [["rf", "var(--series-1)", "Random Forest"], ["reg", "var(--series-2)", "迴歸"]]) {
    s += `<polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" points="${rows.map((r) => `${x(r.k)},${y(r[key])}`).join(" ")}"/>`;
    const c = rows.find((r) => r.k === cur);
    s += `<circle cx="${x(cur)}" cy="${y(c[key])}" r="5" fill="${color}" stroke="var(--surface-1)" stroke-width="2"/>`;
    const last = rows[rows.length - 1];
    s += `<text x="${x(last.k) + 8}" y="${y(last[key]) + (key === "rf" ? -4 : 12)}" style="fill:var(--text-primary)">${name}</text>`;
  }
  s += `<line id="xh" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-secondary)" visibility="hidden"/>`;
  s += `<rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent" id="hit"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("aria-label", `每一層的估價：${rows.map((r) => `${r.k} 樓 RF ${fmt(r.rf)}、迴歸 ${fmt(r.reg)}`).join(";")}`);
  svg.innerHTML = s;
  const tip = $("tip"), xh = svg.querySelector("#xh");
  svg.querySelector("#hit").addEventListener("pointermove", (e) => {
    const b = svg.getBoundingClientRect();
    const px = (e.clientX - b.left) * (W / b.width);
    const k = Math.max(1, Math.min(top, Math.round(1 + ((px - m.l) / (W - m.l - m.r)) * (top - 1))));
    const r = rows[k - 1];
    xh.setAttribute("x1", x(k)); xh.setAttribute("x2", x(k)); xh.setAttribute("visibility", "visible");
    tip.style.display = "block";
    tip.innerHTML = `<strong>${k} 樓${k === cur ? "(目前)" : ""}</strong><br>` +
      `<span class="swatch" style="background:var(--series-1)"></span> RF ${fmt(r.rf)} 萬元/坪<br>` +
      `<span class="swatch" style="background:var(--series-2)"></span> 迴歸 ${fmt(r.reg)} 萬元/坪`;
    const left = (x(k) / W) * b.width;
    tip.style.left = `${left + (left > b.width * 0.6 ? -tip.offsetWidth - 12 : 12)}px`;
    tip.style.top = "20px";
  });
  svg.querySelector("#hit").addEventListener("pointerleave", () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); });
}

function explainCard(raw) {
  const ref = { ...refj.districts[raw.district], quarter: meta.quarter };
  const e = explain(raw, ref, refj.groups, model, meta);
  const yn = (v, t) => `${v ? "有" : "無"}${t}`;
  const ext = ["頂樓增建", "夾層", "其他增建"].filter((_, i) => ref[["has_roof_ext", "has_mezz", "has_other_ext"][i]]);
  const dname = raw.district.slice(2);
  $("ex-head").innerHTML =
    `<strong>${dname}的典型房子</strong>:${ref.btype}、${yn(ref.elevator, "電梯")}、${ref.floor} 樓(共 ${ref.total_floors} 樓)、` +
    `屋齡 ${fmt(ref.age)} 年、${fmt(ref.area_ping)} 坪、${ref.rooms} 房、${yn(ref.has_mgmt, "管理組織")}、${yn(ref.has_park, "車位")}、` +
    `${ext.length ? ext.join("、") : "無增建與夾層"}、${yn(ref.has_furnish, "裝潢")}` +
    `<span class="hint">(該區樣本 ${ref.n_district.toLocaleString()} 筆，其中${ref.btype} ${ref.n_type.toLocaleString()} 筆；各欄位取${ref.btype}的中位數或多數)</span><br>` +
    `典型房子的估價:RF ${fmt(e.xr.rf)}、迴歸 ${fmt(e.xr.reg)} 萬元/坪。` +
    `<strong>這間房子比典型房子 RF ${sgn(e.x.rf - e.xr.rf)}、迴歸 ${sgn(e.x.reg - e.xr.reg)} 萬元/坪</strong>,拆成下面各列(加起來剛好等於這個差)。`;
  const w = [];
  if (ref.n_district < refj.combo_min) w.push(`${dname}的資料很少(${ref.n_district} 筆)，典型房子不一定有代表性。`);
  if (ref.combo_n < refj.combo_min) w.push(`資料中很少「${ref.btype}、${yn(ref.elevator, "電梯")}、總樓層 ${ref.total_floors}」這種組合(${ref.combo_n} 筆),典型房子的估價可能不準。`);
  $("ex-warns").innerHTML = w.map((x) => `<p class="warn">${x}</p>`).join("");

  // 依 RF 絕對值排序(同值依分組順序)，交互作用固定最後；「4」標籤列接在樓層位置之後(只有迴歸)
  const order = e.rows.map((r, i) => ({ ...r, i })).sort((a, b) => Math.abs(b.rf) - Math.abs(a.rf) || a.i - b.i);
  const rows = [];
  for (const r of order) {
    rows.push({ name: r.name, rf: r.rf, reg: r.reg, same: r.same });
    if (r.name === "樓層位置" && e.label != null)
      rows.push({ name: "　其中「4」標籤", rf: null, reg: e.label, sub: true,
        tip: "只有迴歸能拆：就是主要假設二的估計(+0.43%),每間房子的百分比相同。RF 無法把「4」和樓層高低分開。" });
  }
  rows.push({ name: "交互作用", rf: e.inter.rf, reg: e.inter.reg, tip: "分不開的部分：全部的差 − 各組加總。" + INTER_NOTE });

  $("ex-district").textContent =
    `行政區(不在上圖的加總中):同一間房子放在${dname},比放在 37 個行政區的簡單平均 RF ${sgn(e.district.rf)}、迴歸 ${sgn(e.district.reg)} 萬元/坪` +
    `(每區權重相同，不是雙北成交的平均)。`;

  $("ex-table").innerHTML = `<table><tr><th>條件</th><th>Random Forest(萬元/坪)</th><th>迴歸(萬元/坪)</th><th></th></tr>` +
    rows.map((r) => `<tr><td>${r.name}</td><td>${r.rf == null ? "—" : sgn(r.rf)}</td><td>${sgn(r.reg)}</td><td>${r.same ? "和典型房子相同" : ""}</td></tr>`).join("") +
    `<tr><th>合計(這間 − 典型)</th><th>${sgn(e.x.rf - e.xr.rf)}</th><th>${sgn(e.x.reg - e.xr.reg)}</th><th></th></tr></table>`;

  const svg = $("ex-chart"), W = svg.clientWidth || 800, RH = 30, m = { l: 150, r: 150, t: 6, b: 24 };
  const H = m.t + m.b + rows.length * RH;
  const lim = Math.max(1, ...rows.flatMap((r) => [Math.abs(r.rf ?? 0), Math.abs(r.reg)])) * 1.05;
  const cx = m.l + (W - m.l - m.r) / 2, half = (W - m.l - m.r) / 2;
  const X = (v) => cx + (v / lim) * half;
  const bar = (v, y, color) => {
    const x0 = Math.min(cx, X(v)), wd = Math.max(Math.abs(X(v) - cx), v === 0 ? 0 : 1);
    return `<rect x="${x0}" y="${y}" width="${wd}" height="9" rx="2" fill="${color}"/>`;
  };
  let s = "";
  for (const t of niceTicks(-lim, lim, 6)) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--grid)"/>` +
    `<text x="${X(t)}" y="${H - 6}" text-anchor="middle">${t > 0 ? "+" : t < 0 ? "−" : ""}${fmt(Math.abs(t), lim < 10 ? 1 : 0)}</text>`;
  rows.forEach((r, i) => {
    const y = m.t + i * RH;
    s += `<g class="ex-row" data-i="${i}"><rect class="bg" x="0" y="${y}" width="${W}" height="${RH}" fill="transparent"/>` +
      `<text x="${m.l - 10}" y="${y + RH / 2 + 4}" text-anchor="end" class="${r.same ? "same" : ""}" style="${r.same ? "" : "fill:var(--text-primary)"}">${r.name}</text>`;
    if (r.rf != null) s += bar(r.rf, y + 5, "var(--series-1)");
    s += bar(r.reg, y + 16, "var(--series-2)");
    s += `<text x="${W - m.r + 10}" y="${y + RH / 2 + 4}">${r.same ? "和典型房子相同" : `${r.rf == null ? "" : `RF ${sgn(r.rf)}　`}迴歸 ${sgn(r.reg)}`}</text></g>`;
  });
  s += `<line x1="${cx}" x2="${cx}" y1="${m.t}" y2="${H - m.b}" stroke="var(--text-secondary)"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("height", H);
  svg.setAttribute("aria-label", rows.map((r) => `${r.name.trim()}:RF ${r.rf == null ? "無" : sgn(r.rf)}、迴歸 ${sgn(r.reg)} 萬元/坪`).join(";"));
  svg.innerHTML = s;
  const tip = $("ex-tip");
  svg.querySelectorAll(".ex-row").forEach((g) => {
    g.addEventListener("pointermove", (ev) => {
      const r = rows[Number(g.dataset.i)], b = svg.getBoundingClientRect();
      tip.style.display = "block";
      tip.innerHTML = `<strong>${r.name.trim()}</strong>${r.same ? "(和典型房子相同)" : ""}<br>` +
        (r.rf == null ? "" : `<span class="swatch" style="background:var(--series-1)"></span> RF ${sgn(r.rf)} 萬元/坪<br>`) +
        `<span class="swatch" style="background:var(--series-2)"></span> 迴歸 ${sgn(r.reg)} 萬元/坪` + (r.tip ? `<br><span class="hint">${r.tip}</span>` : "");
      const left = ev.clientX - b.left;
      tip.style.left = `${left + (left > b.width * 0.55 ? -tip.offsetWidth - 14 : 14)}px`;
      tip.style.top = `${(Number(g.dataset.i) * RH + m.t) * (b.height / H) + 28}px`;
    });
    g.addEventListener("pointerleave", () => { tip.style.display = "none"; });
  });
}

function niceTicks(lo, hi, n) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((s) => s * mag).find((s) => s >= raw);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) out.push(Number(t.toFixed(6)));
  return out;
}

$("form").addEventListener("submit", estimate);
// 視窗寬度改變時重畫圖(圖的座標依當時的寬度計算)
let resizeTimer, lastW = window.innerWidth;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (window.innerWidth !== lastW && !$("result").hidden && model) { lastW = window.innerWidth; estimate(); }
  }, 200);
});
init().catch((e) => { $("status").textContent = `載入失敗:${e.message}`; });
