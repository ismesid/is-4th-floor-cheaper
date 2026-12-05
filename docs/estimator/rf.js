// 依據 plan/extra_analysis/EX06_估價器網站/v2.md(tag: EX06-v2-locked)第 6.6、6.7 節;
// explain() 依據 v4.md(tag: EX06-v4-locked)第 6.8 節
// 估價器的預測核心：讀模型、由表單原始欄位算衍生欄位、RF 與迴歸預測。
// 網站(app.js)與一致性檢查(code/tests/ex06_check.mjs)共用這一份程式。

const LEAF = 255;

/** 解析 model.bin(已解壓縮)。格式見計畫 6.6。 */
export function parseModel(buf) {
  const dv = new DataView(buf.buffer ?? buf, buf.byteOffset ?? 0, buf.byteLength);
  const magic = String.fromCharCode(...new Uint8Array(dv.buffer, dv.byteOffset, 7));
  if (magic !== "EX06RF1") throw new Error("模型檔格式不符");
  let o = 7;
  const nTrees = dv.getUint32(o, true); o += 4;
  const nFeatures = dv.getUint32(o, true); o += 4;
  const trees = [];
  for (let t = 0; t < nTrees; t++) {
    const n = dv.getUint32(o, true); o += 4;
    const f = new Uint8Array(n), v = new Float64Array(n), r = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      f[i] = dv.getUint8(o);
      v[i] = dv.getFloat64(o + 1, true);
      r[i] = dv.getUint32(o + 9, true);
      o += 13;
    }
    trees.push({ f, v, r });
  }
  if (o !== dv.byteLength) throw new Error("模型檔長度不符");
  return { trees, nFeatures };
}

/** RF 預測(log 單價)。scikit-learn 先把特徵轉成 float32 再和 float64 門檻比較，這裡照做。 */
export function predictRF(model, x) {
  const xf = Float64Array.from(x, Math.fround);
  let s = 0;
  for (const { f, v, r } of model.trees) {
    let i = 0;
    while (f[i] !== LEAF) i = xf[f[i]] <= v[i] ? i + 1 : r[i];
    s += v[i];
  }
  return s / model.trees.length;
}

const num = (v) => Number(v);
const flag = (v) => (v === true || v === 1 || v === "1" || v === "True" || v === "true" ? 1 : 0);

/** 由表單原始欄位算衍生欄位(PRE01、IN03 的定義)。 */
export function derive(raw, meta) {
  const floor = num(raw.floor), tf = num(raw.total_floors), age = num(raw.age), area = num(raw.area_ping);
  const elevator = flag(raw.elevator);
  // PRE01 的輸出檔以 %.10g 儲存 relpos,模型用這個值訓練
  const relpos = Number((floor / tf).toPrecision(meta.relpos_digits));
  const d = {
    floor, total_floors: tf, relpos, age, ln_area: Math.log(area), rooms: num(raw.rooms),
    top: floor === tf ? 1 : 0, f1: floor === 1 ? 1 : 0, f2: floor === 2 ? 1 : 0,
    f4: raw.f4_override ?? (floor === 4 ? 1 : 0), elevator, tower: raw.btype === "住宅大樓" ? 1 : 0,
    has_mgmt: flag(raw.has_mgmt), has_park: flag(raw.has_park), has_roof_ext: flag(raw.has_roof_ext),
    has_mezz: flag(raw.has_mezz), has_other_ext: flag(raw.has_other_ext), has_furnish: flag(raw.has_furnish),
    district: raw.district, quarter: raw.quarter,
  };
  // 迴歸(M5)的數值項
  d.floor_c = floor - 5;
  d.age2 = age ** 2;
  d.floor_c2 = d.floor_c ** 2;
  d.elev_floor_c = elevator * d.floor_c;
  d.elev_floor_c2 = elevator * d.floor_c ** 2;
  d.elev_top = elevator * d.top;
  return d;
}

/** RF 的特徵向量(順序 = meta.rf.features;行政區、季別 one-hot 不 drop)。 */
export function rfVector(d, meta) {
  const x = [...meta.rf.cont, ...meta.rf.bin].map((c) => d[c]);
  for (const [name, cats] of Object.entries(meta.rf.cat)) for (const c of cats) x.push(d[name] === c ? 1 : 0);
  return x;
}

/** 迴歸預測(log 單價;行政區、季別 drop first)。 */
export function predictReg(d, meta) {
  const g = meta.reg;
  let s = g.intercept;
  for (const [c, b] of Object.entries(g.numeric)) s += b * d[c];
  for (const [name, { coef }] of Object.entries(g.cat)) s += coef[d[name]] ?? 0;
  return s;
}

export function predictBoth(raw, model, meta) {
  const d = derive(raw, meta);
  return { d, rf: predictRF(model, rfVector(d, meta)), reg: predictReg(d, meta) };
}

const same = (a, b) => (typeof a === "string" && Number.isNaN(Number(a))) || (typeof b === "string" && Number.isNaN(Number(b)))
  ? String(a) === String(b) : Number(a) === Number(b);

/**
 * v4 第 6.8 節：這間房子(raw)和同區典型房子(ref)的差異，拆成各組的影響(萬元/坪)。
 * 第 g 組的影響 = P(x) − P(x 但第 g 組換成典型房子的值);交互作用 = [P(x) − P(x_ref)] − Σ 各組。
 * 行政區另外和 37 區的簡單平均比較；迴歸的「4」標籤列只在 f4(x) ≠ f4(x_ref) 時計算。
 */
export function explain(raw, ref, groups, model, meta) {
  const P = (r) => { const p = predictBoth(r, model, meta); return { rf: Math.exp(p.rf), reg: Math.exp(p.reg) }; };
  const x = P(raw), xr = P({ ...ref, district: raw.district, quarter: raw.quarter });
  const rows = groups.map(({ name, fields }) => {
    const y = { ...raw };
    for (const f of fields) y[f] = ref[f];
    const p = P(y);
    return { name, fields, same: fields.every((f) => same(raw[f], ref[f])), rf: x.rf - p.rf, reg: x.reg - p.reg };
  });
  const sum = (k) => rows.reduce((a, r) => a + r[k], 0);
  const inter = { rf: x.rf - xr.rf - sum("rf"), reg: x.reg - xr.reg - sum("reg") };
  let drf = 0, dreg = 0;
  for (const d of meta.districts) { const p = P({ ...raw, district: d }); drf += p.rf; dreg += p.reg; }
  const district = { rf: x.rf - drf / meta.districts.length, reg: x.reg - dreg / meta.districts.length };
  const f4x = Number(raw.floor) === 4 ? 1 : 0, f4r = Number(ref.floor) === 4 ? 1 : 0;
  const label = f4x === f4r ? null
    : x.reg - Math.exp(predictReg(derive({ ...raw, f4_override: f4r }, meta), meta));
  return { x, xr, rows, inter, district, label };
}
