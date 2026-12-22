// 브라우저 안에서 실제로 학습하는 순수 JS 엔진 (외부 라이브러리 없음, import 없음 → 워커·메인·node 어디서나 그대로 쓴다)
// 미리 계산한 결과(rounds/*/ml.json, dl.json)에 없는 설정으로 학습할 때만 쓴다. 결과 객체의 모양은 tools/precompute.py와 같다.
//
// 느린 PC에서도 끝나도록 줄인 것 (모두 설정만으로 정해지므로 같은 설정이면 결과도 같다):
//  - Random Forest: 나무 수는 최대 RF_TREES개(입력이 12개보다 많으면 그만큼 줄여 최소 16개), 나무 하나가 보는 행은 최대 RF_ROWS개
//  - 트리 계열: 값을 최대 255구간(LightGBM은 64구간)으로 묶어 분할점을 찾는다(히스토그램 방식)
//  - 범주: 컬럼마다 많이 나온 값 MAX_CAT개까지만 원-핫(번호처럼 거의 겹치지 않는 값은 쓰지 않음), 나머지는 '처음 보는 값'처럼 0으로 둔다
//  - 분류 클래스: 많이 나온 MAX_CLASS개까지만 학습하고, 나머지 클래스의 행은 평가 때 틀린 것으로 센다. 클래스가 6개 이상이면 학습 행은 최대 3,000개
//  - 딥러닝: 계산량 한도(DL_BUDGET)를 넘는 설정은 층 너비 → 한 Epoch에 쓰는 행 순서로 줄이고, 한도나 시간 상한에 닿으면 그때까지의 결과로 끝낸다
const RF_TREES = 40, RF_ROWS = 5000, MAX_CAT = 40, MAX_CLASS = 12, MULTI_ROWS = 3000;
const DL_BUDGET = 5e9, DL_MS = 25000;
const SEED = 123;

/* ---------- 도구 ---------- */
export function hash(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return h >>> 0; }
export function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function normal(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); }
function shuffle(a, r) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
const range = n => Array.from({ length: n }, (_, i) => i);
const miss = v => v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v));
const fin = (v, d = 0) => (Number.isFinite(v) ? v : d);
const rd = (v, d = 4) => fin(Number(fin(v).toFixed(d)));
const clean = P => { for (let i = 0; i < P.length; i++) if (!Number.isFinite(P[i])) P[i] = 0; return P; };
const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
export class LearnError extends Error { constructor(code, message) { super(message); this.code = code; } }

/* ---------- 입력 준비 ---------- */
// spec.cols: [{ name, cat, values }], spec.y: { name, values }
// 결측치: 수치형은 평균, 범주형은 최빈값으로 채운다. 정답(타깃)이 빈 행은 뺀다.
function encoder(cols, rows) {
  const parts = cols.map(c => {
    if (!c.cat) {
      let s = 0, n = 0;
      const num = miss(c.values.find(v => !miss(v))) || typeof c.values.find(v => !miss(v)) === 'number';
      let map = null;
      if (!num) { // 문자 컬럼을 수치형으로 지정: 정렬 순서 번호로 바꿔 진행한다
        const nums = c.values.every(v => miss(v) || Number.isFinite(Number(v)));
        map = nums ? null : new Map([...new Set(c.values.filter(v => !miss(v)).map(String))].sort(cmp).map((v, i) => [v, i]));
      }
      const get = v => { if (miss(v) || v === '') return NaN; return map ? (map.has(String(v)) ? map.get(String(v)) : NaN) : Number(v); };
      for (const i of rows) { const v = get(c.values[i]); if (Number.isFinite(v)) { s += v; n++; } }
      const fill = n ? s / n : 0;
      return { c, w: 1, names: [c.name], put(v, out, o) { const x = get(v); out[o] = Number.isFinite(x) ? x : fill; } };
    }
    const m = new Map();
    for (const i of rows) { const v = c.values[i]; if (!miss(v)) { const k = String(v); m.set(k, (m.get(k) || 0) + 1); } }
    const top = [...m.entries()].sort((a, b) => b[1] - a[1] || cmp(a[0], b[0]));
    const cats = top.slice(0, MAX_CAT).filter(e => top.length <= MAX_CAT || e[1] > 2).map(e => e[0]).sort(cmp), at = new Map(cats.map((k, i) => [k, i])), mode = top.length ? top[0][0] : null;
    return { c, w: Math.max(1, cats.length), names: cats.length ? cats.map(k => `${c.name}_${k}`) : [c.name],
      put(v, out, o) { const k = miss(v) || v === '' ? mode : String(v); if (at.has(k)) out[o + at.get(k)] = 1; } };
  });
  let p = 0; for (const q of parts) { q.off = p; p += q.w; }
  const numeric = new Uint8Array(p); parts.forEach(q => { if (!q.c.cat) numeric[q.off] = 1; });
  return {
    p, numeric, parts,
    matrix(rows_) { const X = new Float64Array(rows_.length * p); parts.forEach(q => { for (let i = 0; i < rows_.length; i++) q.put(q.c.values[rows_[i]], X, i * p + q.off); }); return { n: rows_.length, p, X }; },
    records(list) { const X = new Float64Array(list.length * p); list.forEach((r, i) => parts.forEach(q => q.put(r[q.c.name], X, i * p + q.off))); return { n: list.length, p, X }; },
  };
}
function target(spec, task) {
  const v = spec.y.values, rows = [];
  for (let i = 0; i < v.length; i++) if (!miss(v[i])) rows.push(i);
  if (rows.length < 10) throw new LearnError('rows', `학습에 쓸 수 있는 행이 ${rows.length}개뿐입니다. 데이터 가공에서 행이 너무 많이 제거되지 않았는지 확인해 주세요.`);
  if (task === 'regression') {
    const y = new Float64Array(v.length).fill(NaN);
    for (const i of rows) y[i] = Number(v[i]);
    if (rows.some(i => !Number.isFinite(y[i]))) throw new LearnError('type', `${spec.y.name} 컬럼은 문자 값이라 숫자를 예측하는 학습을 할 수 없습니다. 데이터 유형이나 Output 컬럼을 확인해 주세요.`);
    return { y, rows, classes: null };
  }
  const m = new Map(); for (const i of rows) m.set(v[i], (m.get(v[i]) || 0) + 1);
  const all = [...m.entries()].sort((a, b) => b[1] - a[1] || cmp(a[0], b[0]));
  const classes = all.slice(0, MAX_CLASS).map(e => e[0]).sort(cmp), at = new Map(classes.map((c, i) => [c, i]));
  const y = new Float64Array(v.length).fill(-1);
  for (const i of rows) y[i] = at.has(v[i]) ? at.get(v[i]) : -1;
  return { y, rows, classes, dropped: all.length - classes.length };
}
// 무작위로 나누기. strat이면 클래스 비율을 유지한다
function split(rows, frac, r, y = null) {
  const a = [], b = [];
  const groups = new Map();
  for (const i of rows) { const k = y ? y[i] : 0; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(i); }
  for (const g of groups.values()) { shuffle(g, r); const n = Math.min(g.length, Math.round(g.length * frac)); a.push(...g.slice(0, n)); b.push(...g.slice(n)); }
  if (!b.length) b.push(...a.splice(-Math.max(1, Math.floor(a.length / 10))));
  if (!a.length) a.push(...b.splice(-Math.max(1, Math.floor(b.length / 10))));
  return [shuffle(a, r), shuffle(b, r)];
}
// 학습에 쓸 클래스의 행만 남긴다. 값이 거의 다 다른 컬럼을 분류 타깃으로 고르면 남는 행이 거의 없으므로, 그때는 전체에서 그 클래스의 행을 모두 쓴다
function known(tr, t) { const a = tr.filter(i => t.y[i] >= 0); return a.length >= 10 ? a : t.rows.filter(i => t.y[i] >= 0); }
function kfolds(rows, k, r, y = null) {
  const out = Array.from({ length: k }, () => []), groups = new Map();
  for (const i of rows) { const c = y ? y[i] : 0; if (!groups.has(c)) groups.set(c, []); groups.get(c).push(i); }
  let at = 0; for (const g of groups.values()) for (const i of shuffle(g, r)) out[at++ % k].push(i);
  return out;
}

/* ---------- 지표 ---------- */
function statsOf(cm, n) { // cm: [실제][예측]
  const K = cm.length, row = cm.map(r => r.reduce((a, b) => a + b, 0)), col = cm.map((_, j) => cm.reduce((a, r) => a + r[j], 0));
  let hit = 0, pr = 0, rc = 0, f = 0, wp = 0, wr = 0, wf = 0, L = 0, pe = 0, s2r = 0, s2c = 0;
  for (let i = 0; i < K; i++) {
    hit += cm[i][i]; pe += row[i] * col[i]; s2r += row[i] ** 2; s2c += col[i] ** 2;
    if (!row[i] && !col[i]) continue;
    const P = col[i] ? cm[i][i] / col[i] : 0, R = row[i] ? cm[i][i] / row[i] : 0, F = P + R ? (2 * P * R) / (P + R) : 0;
    L++; pr += P; rc += R; f += F; wp += P * row[i]; wr += R * row[i]; wf += F * row[i];
  }
  const den = Math.sqrt((n * n - s2c) * (n * n - s2r));
  return { acc: hit / n, pm: pr / L, rm: rc / L, fm: f / L, pw: wp / n, rw: wr / n, fw: wf / n, kappa: n * n === pe ? 0 : (n * hit - pe) / (n * n - pe), mcc: den ? (hit * n - pe) / den : 0 };
}
function confusion(y, pred, K) { // 학습에서 뺀 클래스(-1)는 마지막 줄로 모은다
  const extra = y.some(v => v < 0), cm = Array.from({ length: K + (extra ? 1 : 0) }, () => new Array(K + (extra ? 1 : 0)).fill(0));
  for (let i = 0; i < y.length; i++) cm[y[i] < 0 ? K : y[i]][pred[i]]++;
  return cm;
}
const argmax = (P, i, K) => { let b = 0; for (let k = 1; k < K; k++) if (P[i * K + k] > P[i * K + b]) b = k; return b; };
function aucOf(y, P, K, k) {
  const n = y.length, ix = Uint32Array.from(range(n)), s = i => P[i * K + k];
  ix.sort((a, b) => s(a) - s(b));
  let pos = 0, sum = 0;
  for (let i = 0; i < n;) { let j = i + 1; while (j < n && s(ix[j]) === s(ix[i])) j++; const rank = (i + j + 1) / 2; for (let t = i; t < j; t++) if (y[ix[t]] === k) { pos++; sum += rank; } i = j; }
  return pos && pos < n ? (sum - (pos * (pos + 1)) / 2) / (pos * (n - pos)) : null;
}
function clsMetrics(y, P, K) {
  const pred = range(y.length).map(i => argmax(P, i, K)), s = statsOf(confusion(y, pred, K), y.length);
  const a = (K === 2 ? [1] : range(K)).map(k => (K < 2 ? null : aucOf(y, P, K, k))).filter(v => v !== null);
  return { Accuracy: s.acc, AUC: a.length ? a.reduce((x, z) => x + z, 0) / a.length : 0, Recall: s.rm, 'Prec.': s.pw, F1: s.fw, Kappa: s.kappa, MCC: s.mcc };
}
function regMetrics(y, p) {
  const n = y.length; let ae = 0, se = 0, le = 0, pe = 0, mu = 0, st = 0;
  for (const v of y) mu += v / n;
  for (let i = 0; i < n; i++) {
    const e = p[i] - y[i]; ae += Math.abs(e); se += e * e; st += (y[i] - mu) ** 2;
    le += (Math.log1p(Math.max(0, p[i])) - Math.log1p(Math.max(0, y[i]))) ** 2; pe += Math.abs(e) / Math.max(Math.abs(y[i]), 2.220446049250313e-16);
  }
  return { MAE: ae / n, MSE: se / n, RMSE: Math.sqrt(se / n), R2: st ? 1 - se / st : 0, RMSLE: Math.sqrt(le / n), MAPE: pe / n };
}
function thin(a, b, n = 60) {
  const ix = a.length > n ? [...new Set(range(n).map(i => Math.round((i * (a.length - 1)) / (n - 1))))] : range(a.length);
  return [ix.map(i => rd(a[i])), ix.map(i => rd(b[i]))];
}
function holdoutEval(y, P, K, classes) {
  const lab = classes.map(String), pred = range(y.length).map(i => argmax(P, i, K));
  const cm = confusion(y, pred, K).slice(0, K).map(r => r.slice(0, K)), report = {}, roc = {}, pr = {};
  for (let k = 0; k < K; k++) {
    const tp = cm[k][k], act = cm[k].reduce((a, b) => a + b, 0), pp = pred.filter(v => v === k).length;
    const p = pp ? tp / pp : 0, r = act ? tp / act : 0;
    report[lab[k]] = { precision: rd(p), recall: rd(r), 'f1-score': p + r ? rd((2 * p * r) / (p + r)) : 0 };
    if (K === 2 && k === 0) continue;
    const ix = range(y.length).sort((a, b) => P[b * K + k] - P[a * K + k]), pos = y.filter(v => v === k).length, neg = y.length - pos;
    const fpr = [0], tpr = [0], rec = [0], prec = [1]; let t = 0, f = 0, ap = 0, last = 0;
    ix.forEach((i, j) => {
      if (y[i] === k) t++; else f++;
      if (j + 1 < ix.length && P[ix[j + 1] * K + k] === P[i * K + k]) return;
      const R = pos ? t / pos : 0, Q = t / (t + f);
      fpr.push(neg ? f / neg : 0); tpr.push(R); rec.push(R); prec.push(Q); ap += (R - last) * Q; last = R;
    });
    const [fx, tx] = thin(fpr, tpr), [rx, px] = thin(rec.reverse(), prec.reverse());
    roc[lab[k]] = { fpr: fx, tpr: tx, auc: rd(aucOf(y, P, K, k) ?? 0) }; pr[lab[k]] = { recall: rx, precision: px, ap: rd(ap) };
  }
  return { labels: lab, cm, report, roc, pr };
}

/* ---------- 선형 모델 ---------- */
function scaler(D, center) { // 수치형은 평균 0·표준편차 1로 맞춰 푼다(원-핫은 그대로)
  const { n, p, X } = D, mu = new Float64Array(p), sd = new Float64Array(p).fill(1);
  for (let j = 0; j < p; j++) {
    let s = 0, q = 0; for (let i = 0; i < n; i++) s += X[i * p + j]; s /= n;
    for (let i = 0; i < n; i++) q += (X[i * p + j] - s) ** 2; q = Math.sqrt(q / n);
    const bin = !D.numeric[j]; mu[j] = center && !bin ? s : 0; sd[j] = bin || !(q > 1e-12) ? 1 : q;
  }
  return { mu, sd };
}
function applyScale(D, S) { const { n, p, X } = D, Z = new Float64Array(X.length); for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) Z[i * p + j] = (X[i * p + j] - S.mu[j]) / S.sd[j]; return Z; }
function fitLinear(D, y, prm) {
  const icpt = String(prm.fit_intercept ?? 'true') !== 'false', S = scaler(D, icpt), Z = applyScale(D, S), p = D.p, q = p + 1;
  const A = new Float64Array(q * q), b = new Float64Array(q), nz = new Int32Array(q);
  for (let i = 0; i < D.n; i++) {
    let m = 0; const o = i * p;
    for (let j = 0; j < p; j++) if (Z[o + j] !== 0) nz[m++] = j;
    for (let a = 0; a < m; a++) { const ja = nz[a], v = Z[o + ja]; b[ja] += v * y[i]; for (let c = 0; c <= a; c++) A[ja * q + nz[c]] += v * Z[o + nz[c]]; if (icpt) A[p * q + ja] += v; }
    if (icpt) { A[p * q + p] += 1; b[p] += y[i]; }
  }
  if (!icpt) A[p * q + p] = 1;
  for (let j = 0; j < p; j++) A[j * q + j] += 1e-7 * D.n;
  for (let j = 0; j < q; j++) for (let i = j; i < q; i++) { // 촐레스키
    let s = A[i * q + j]; for (let k = 0; k < j; k++) s -= A[i * q + k] * A[j * q + k];
    A[i * q + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / A[j * q + j];
  }
  for (let i = 0; i < q; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= A[i * q + k] * b[k]; b[i] = s / A[i * q + i]; }
  for (let i = q - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < q; k++) s -= A[k * q + i] * b[k]; b[i] = s / A[i * q + i]; }
  return T => { const W = applyScale(T, S), out = new Float64Array(T.n); for (let i = 0; i < T.n; i++) { let s = icpt ? b[p] : 0; for (let j = 0; j < p; j++) s += W[i * p + j] * b[j]; out[i] = s; } return out; };
}
function fitLogistic(D, y, K, prm) { // L-BFGS, 벌점은 원래 단위의 계수 기준(sklearn과 같은 뜻)
  const S = scaler(D, true), Z = applyScale(D, S), { n, p } = D, M = K === 2 ? 1 : K, q = p + 1, N = M * q;
  const lam = 1 / Math.max(0.001, Number(prm.C ?? 1)), l1 = prm.penalty === 'l1';
  const g = new Float64Array(N), s = new Float64Array(M);
  const f = (w, grad) => {
    grad.fill(0); let loss = 0;
    for (let i = 0; i < n; i++) {
      const o = i * p; let mx = -Infinity;
      for (let m = 0; m < M; m++) { let z = w[m * q + p]; for (let j = 0; j < p; j++) z += w[m * q + j] * Z[o + j]; s[m] = z; if (z > mx) mx = z; }
      if (M === 1) { const z = s[0], t = y[i]; loss += z > 0 ? Math.log1p(Math.exp(-z)) + (1 - t) * z : Math.log1p(Math.exp(z)) - t * z; s[0] = 1 / (1 + Math.exp(-z)) - t; } else {
        let e = 0; for (let m = 0; m < M; m++) e += s[m] = Math.exp(s[m] - mx);
        for (let m = 0; m < M; m++) s[m] /= e; loss -= Math.log(Math.max(s[y[i]], 1e-300)); s[y[i]] -= 1;
      }
      for (let m = 0; m < M; m++) { const d = s[m], a = m * q; for (let j = 0; j < p; j++) grad[a + j] += d * Z[o + j]; grad[a + p] += d; }
    }
    for (let m = 0; m < M; m++) for (let j = 0; j < p; j++) {
      const a = m * q + j, u = w[a] / S.sd[j];
      if (l1) { const r = Math.sqrt(u * u + 1e-8); loss += lam * r; grad[a] += (lam * u) / r / S.sd[j]; } else { loss += 0.5 * lam * u * u; grad[a] += (lam * u) / S.sd[j]; }
    }
    return loss;
  };
  let w = new Float64Array(N), L = f(w, g); const H = [];
  const dot = (a, b) => { let t = 0; for (let i = 0; i < N; i++) t += a[i] * b[i]; return t; };
  for (let it = 0; it < 60; it++) {
    const d = Float64Array.from(g), al = [];
    for (let h = H.length - 1; h >= 0; h--) { const a = dot(H[h].s, d) * H[h].r; al[h] = a; for (let i = 0; i < N; i++) d[i] -= a * H[h].y[i]; }
    const k = H.length ? 1 / (H[H.length - 1].r * dot(H[H.length - 1].y, H[H.length - 1].y)) : 4 / n;
    for (let i = 0; i < N; i++) d[i] *= k;
    for (let h = 0; h < H.length; h++) { const b = dot(H[h].y, d) * H[h].r; for (let i = 0; i < N; i++) d[i] += (al[h] - b) * H[h].s[i]; }
    let gd = dot(g, d), t = 1; if (!(gd > 0)) break;
    const w2 = new Float64Array(N), g2 = new Float64Array(N); let L2 = Infinity;
    for (let ls = 0; ls < 12; ls++, t *= 0.5) { for (let i = 0; i < N; i++) w2[i] = w[i] - t * d[i]; L2 = f(w2, g2); if (L2 <= L - 1e-4 * t * gd) break; }
    if (!(L2 < L)) break;
    const sv = new Float64Array(N), yv = new Float64Array(N); for (let i = 0; i < N; i++) { sv[i] = w2[i] - w[i]; yv[i] = g2[i] - g[i]; }
    const sy = dot(sv, yv); if (sy > 1e-12) { H.push({ s: sv, y: yv, r: 1 / sy }); if (H.length > 8) H.shift(); }
    const done = L - L2 < 1e-6 * Math.max(1, L); w = w2; g.set(g2); L = L2; if (done) break;
  }
  return T => {
    const W = applyScale(T, S), P = new Float64Array(T.n * K);
    for (let i = 0; i < T.n; i++) {
      let mx = -Infinity; for (let m = 0; m < M; m++) { let z = w[m * q + p]; for (let j = 0; j < p; j++) z += w[m * q + j] * W[i * p + j]; s[m] = z; if (z > mx) mx = z; }
      if (M === 1) { P[i * 2 + 1] = 1 / (1 + Math.exp(-s[0])); P[i * 2] = 1 - P[i * 2 + 1]; } else { let e = 0; for (let m = 0; m < M; m++) e += P[i * K + m] = Math.exp(s[m] - mx); for (let m = 0; m < M; m++) P[i * K + m] /= e; }
    }
    return P;
  };
}

/* ---------- K 최근접 이웃 ---------- */
// 퍼짐이 가장 큰 컬럼으로 정렬해 두고 가까운 쪽부터 넓혀 가며, 그 컬럼 차이만으로도 이미 먼 구간은 보지 않는다(결과는 전수 비교와 같다)
function neighbors(D, k) {
  const { n, p, X } = D, va = range(p).map(j => { let s = 0, q = 0; for (let i = 0; i < n; i++) s += X[i * p + j]; s /= n; for (let i = 0; i < n; i++) q += (X[i * p + j] - s) ** 2; return q; });
  const ord = range(p).sort((a, b) => va[b] - va[a]), f0 = ord[0];
  const ix = Uint32Array.from(range(n)).sort((a, b) => X[a * p + f0] - X[b * p + f0] || a - b), R = new Float64Array(n * p);
  for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) R[i * p + j] = X[ix[i] * p + ord[j]];
  k = Math.min(k, n);
  const bd = new Float64Array(k), bi = new Int32Array(k), z = new Float64Array(p);
  return (Q, o) => {
    for (let j = 0; j < p; j++) z[j] = Q[o + ord[j]];
    let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (R[m * p] < z[0]) lo = m + 1; else hi = m; }
    let a = lo - 1, b = lo, c = 0, worst = Infinity;
    while (a >= 0 || b < n) {
      const da = a >= 0 ? z[0] - R[a * p] : Infinity, db = b < n ? R[b * p] - z[0] : Infinity;
      const i = da < db ? a-- : b++, d0 = Math.min(da, db); let d = d0 * d0;
      if (d >= worst) break;
      const r = i * p; for (let j = 1; j < p && d < worst; j++) { const e = R[r + j] - z[j]; d += e * e; }
      if (d >= worst) continue;
      let t = c < k ? c++ : k - 1; while (t > 0 && bd[t - 1] > d) { bd[t] = bd[t - 1]; bi[t] = bi[t - 1]; t--; } bd[t] = d; bi[t] = i;
      if (c === k) worst = bd[k - 1];
    }
    return { n: c, d: bd, i: bi, ix };
  };
}
function fitKnn(D, y, K, prm) {
  const nn = neighbors(D, Math.max(1, Number(prm.n_neighbors ?? 5))), dist = prm.weights === 'distance';
  return T => {
    const out = new Float64Array(T.n * (K || 1));
    for (let i = 0; i < T.n; i++) {
      const r = nn(T.X, i * T.p), zero = dist && r.d[0] === 0; let sw = 0;
      for (let t = 0; t < r.n; t++) { const w = !dist ? 1 : zero ? (r.d[t] === 0 ? 1 : 0) : 1 / Math.sqrt(r.d[t]), v = y[r.ix[r.i[t]]]; sw += w; if (K) out[i * K + v] += w; else out[i] += w * v; }
      for (let c = 0; c < (K || 1); c++) out[i * (K || 1) + c] /= sw;
    }
    return out;
  };
}

/* ---------- 트리 ---------- */
function binner(D, max = 255) {
  const { n, p, X } = D, edges = [];
  for (let j = 0; j < p; j++) {
    const v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = X[i * p + j]; v.sort();
    const u = []; for (let i = 0; i < n; i++) if (!i || v[i] !== v[i - 1]) u.push(v[i]);
    let e = [];
    if (u.length <= max) for (let i = 1; i < u.length; i++) e.push((u[i] + u[i - 1]) / 2);
    else for (let b = 1; b < max; b++) { const t = Math.floor((b * n) / max), m = (v[t] + v[t - 1]) / 2; if (v[t] !== v[t - 1] && m !== e[e.length - 1]) e.push(m); else if (v[t] !== v[0] && v[t] !== e[e.length - 1] && (!e.length || v[t] > e[e.length - 1])) e.push(v[t] - Math.abs(v[t]) * 1e-15); }
    edges.push(Float64Array.from(e));
  }
  const codes = T => edges.map((e, j) => { const c = new Uint8Array(T.n); for (let i = 0; i < T.n; i++) { const x = T.X[i * T.p + j]; let lo = 0, hi = e.length; while (lo < hi) { const m = (lo + hi) >> 1; if (e[m] < x) lo = m + 1; else hi = m; } c[i] = lo; } return c; });
  return { codes, nb: edges.map(e => e.length + 1) };
}
// 한 그루. K가 0이면 회귀, 2 이상이면 분류(잎에 클래스 비율). 2클래스 gini는 0/1 회귀와 분할이 같다.
function growTree(B, nb, y, idx, K, o) {
  const F = [], T = [], Lc = [], Rc = [], V = [], p = B.length, multi = K > 2, entropy = o.entropy && K > 0, total = idx.length;
  const cnt = new Float64Array(256), sum = new Float64Array(256 * Math.max(1, multi ? K : 1)), tmp = new Int32Array(idx.length), feats = range(p), sc = new Int32Array(24), sv = new Float64Array(24), oy = new Float64Array(idx.length);
  const cl = new Float64Array(multi ? K : 1), ct = new Float64Array(multi ? K : 1);
  const H = (n, s) => { const q = s / n; return q <= 0 || q >= 1 ? 0 : -n * (q * Math.log2(q) + (1 - q) * Math.log2(1 - q)); };
  const score = (nl, sl, nr, sr) => (entropy ? -(H(nl, sl) + H(nr, sr)) : (sl * sl) / nl + (sr * sr) / nr);
  const mscore = (n, c) => { let s = 0; if (entropy) { for (let k = 0; k < K; k++) if (c[k] > 0) s += c[k] * Math.log2(c[k] / n); return s; } for (let k = 0; k < K; k++) s += c[k] * c[k]; return s / n; };
  const stack = [[0, idx.length, 0, -1, 0]];
  while (stack.length) {
    const [a, b, dep, par, side] = stack.pop(), n = b - a, id = F.length;
    F.push(-1); T.push(0); Lc.push(-1); Rc.push(-1);
    if (par >= 0) { if (side) Rc[par] = id; else Lc[par] = id; }
    let S = 0, same = true; const y0 = y[idx[a]];
    if (multi) { ct.fill(0); for (let i = a; i < b; i++) { const v = y[idx[i]]; ct[v]++; if (v !== y0) same = false; } V.push(Array.from(ct, v => v / n)); } else { for (let i = a; i < b; i++) { const v = oy[i] = y[idx[i]]; S += v; if (v !== y0) same = false; } V.push(S / n); }
    if (same || n < 2 || dep >= o.depth) continue;
    if (o.mtry < p) for (let i = 0; i < p - 1; i++) { const j = i + Math.floor(o.r() * (p - i)), t = feats[i]; feats[i] = feats[j]; feats[j] = t; }
    const base = multi ? mscore(n, ct) : entropy ? -H(n, S) : (S * S) / n; let best = base + 1e-9 * Math.max(1, Math.abs(base)), bf = -1, bt = 0, tried = 0;
    for (let q = 0; q < p && tried < o.mtry; q++) {
      const f = feats[q], C = B[f], m = nb[f]; if (m < 2) continue;
      if (!multi && n <= 24) {
        let lo = 0; for (let i = a; i < b; i++) { const r = idx[i], c = C[r], v = y[r]; let t = lo++; while (t > 0 && sc[t - 1] > c) { sc[t] = sc[t - 1]; sv[t] = sv[t - 1]; t--; } sc[t] = c; sv[t] = v; }
        if (sc[0] === sc[n - 1]) continue; tried++;
        let sl = 0; for (let i = 0; i < n - 1; i++) { sl += sv[i]; if (sc[i] === sc[i + 1]) continue; const g = score(i + 1, sl, n - i - 1, S - sl); if (g > best) { best = g; bf = f; bt = (sc[i] + sc[i + 1]) >> 1; } }
        continue;
      }
      cnt.fill(0, 0, m); let used = 0;
      if (multi) {
        sum.fill(0, 0, m * K); for (let i = a; i < b; i++) { const r = idx[i], c = C[r]; if (!cnt[c]++) used++; sum[c * K + y[r]]++; }
        if (used < 2) continue; tried++; cl.fill(0); let nl = 0; const cr = Float64Array.from(ct);
        for (let c = 0; c < m - 1; c++) { if (!cnt[c]) continue; nl += cnt[c]; if (nl === n) break; for (let k = 0; k < K; k++) { cl[k] += sum[c * K + k]; cr[k] -= sum[c * K + k]; } const g = mscore(nl, cl) + mscore(n - nl, cr); if (g > best) { best = g; bf = f; bt = c; } }
      } else {
        sum.fill(0, 0, m); for (let i = a; i < b; i++) { const c = C[idx[i]]; cnt[c]++; sum[c] += oy[i]; } for (let c = 0; c < m; c++) if (cnt[c]) used++;
        if (used < 2) continue; tried++; let nl = 0, sl = 0;
        for (let c = 0; c < m - 1; c++) { if (!cnt[c]) continue; nl += cnt[c]; if (nl === n) break; sl += sum[c]; const g = score(nl, sl, n - nl, S - sl); if (g > best) { best = g; bf = f; bt = c; } }
      }
    }
    if (bf < 0 || (o.minDec > 0 && ((best - base) * (K && !entropy && !multi ? 2 : 1)) / total < o.minDec)) continue;
    F[id] = bf; T[id] = bt; const C = B[bf]; let l = a, r = 0;
    for (let i = a; i < b; i++) { const v = idx[i]; if (C[v] <= bt) idx[l++] = v; else tmp[r++] = v; }
    for (let i = 0; i < r; i++) idx[l + i] = tmp[i];
    stack.push([l, b, dep + 1, id, 1], [a, l, dep + 1, id, 0]);
  }
  return { F: Int32Array.from(F), T: Int32Array.from(T), L: Int32Array.from(Lc), R: Int32Array.from(Rc), V, multi };
}
function addTree(t, C, n, K, out) {
  for (let i = 0; i < n; i++) {
    let q = 0; while (t.F[q] >= 0) q = C[t.F[q]][i] <= t.T[q] ? t.L[q] : t.R[q];
    if (!K) out[i] += t.V[q]; else if (t.multi) for (let k = 0; k < K; k++) out[i * K + k] += t.V[q][k]; else if (K === 2) { out[i * 2 + 1] += t.V[q]; out[i * 2] += 1 - t.V[q]; } else out[i] += 1;
  }
}
const forest = (trees, bn, K) => T => { const C = bn.codes(T), out = new Float64Array(T.n * (K || 1)); for (const t of trees) addTree(t, C, T.n, K, out); for (let i = 0; i < out.length; i++) out[i] /= trees.length; return out; };
const binOf = D => (D.bn ||= (() => { const bn = binner(D); bn.own = bn.codes(D); return bn; })());
function fitTree(D, y, K, prm, r) {
  const bn = binOf(D), depth = Number(prm.max_depth) > 0 ? Number(prm.max_depth) : K > 2 ? 14 : 60;
  return forest([growTree(bn.own, bn.nb, y, Int32Array.from(range(D.n)), K, { depth, mtry: D.p, r, entropy: prm.criterion === 'entropy', minDec: Number(prm.min_impurity_decrease) || 0 })], bn, K);
}
async function fitForest(D, y, K, prm, r, tick) {
  const bn = binOf(D), nt = Math.max(1, Math.min(Math.max(16, Math.round(RF_TREES * Math.min(1, 12 / D.p))), Math.round(Number(prm.n_estimators ?? 100)))), m = Math.min(D.n, RF_ROWS), trees = [];
  // 회귀의 기본값은 sklearn처럼 모든 컬럼을 보되, 시간을 줄이려고 2/3만 본다. log2를 고르면 log2(p)개
  const mtry = Math.max(1, Math.min(D.p, prm.max_features === 'log2' ? Math.floor(Math.log2(D.p)) : K ? Math.floor(Math.sqrt(D.p)) : Math.ceil((D.p * 2) / 3)));
  for (let t = 0; t < nt; t++) {
    const idx = new Int32Array(m); for (let i = 0; i < m; i++) idx[i] = Math.floor(r() * D.n);
    trees.push(growTree(bn.own, bn.nb, y, idx, K, { depth: K > 2 ? 14 : 60, mtry, r })); if (t % 8 === 7) await tick(t / nt);
  }
  return forest(trees, bn, K);
}
async function fitBoost(D, y, K, prm, r, tick) {
  const bn = binner(D, 64), B = bn.codes(D), nb = bn.nb, { n, p } = D, M = K > 2 ? K : 1, lr = 0.1;
  const rounds = M > 1 ? Math.max(12, Math.min(100, Math.floor(240 / M))) : 100;
  const leaves = Math.max(2, Math.round(Number(prm.num_leaves ?? 31))), minLeaf = Math.max(1, Math.round(Number(prm.min_data_in_leaf ?? 20))), md = Number(prm.max_depth ?? -1) > 0 ? Number(prm.max_depth) : 99;
  const off = []; let tot = 0; for (let f = 0; f < p; f++) { off.push(tot); tot += nb[f]; }
  const init = new Float64Array(M), S = new Float64Array(n * M), g = new Float64Array(n), hs = new Float64Array(n), trees = [];
  if (!K) { let s = 0; for (const v of y) s += v; init[0] = s / n; } else for (let m = 0; m < M; m++) { let c = 0; for (const v of y) if (v === (M > 1 ? m : 1)) c++; const q = Math.min(1 - 1e-6, Math.max(1e-6, c / n)); init[m] = M > 1 ? Math.log(q) : Math.log(q / (1 - q)); }
  for (let i = 0; i < n; i++) for (let m = 0; m < M; m++) S[i * M + m] = init[m];
  const idx = new Int32Array(n), tmp = new Int32Array(n), pr = new Float64Array(n * M), pool = [], og = new Float64Array(n), oh = new Float64Array(n);
  const hist = (a, b) => {
    const h = pool.pop() || new Float64Array(tot * 3), n1 = b - a; h.fill(0);
    for (let i = 0; i < n1; i++) { const q = idx[a + i]; og[i] = g[q]; oh[i] = hs[q]; }
    for (let f = 0; f < p; f++) { const C = B[f], o = off[f]; for (let i = 0; i < n1; i++) { const z = (o + C[idx[a + i]]) * 3; h[z] += og[i]; h[z + 1] += oh[i]; h[z + 2]++; } } return h;
  };
  const find = L => {
    L.gain = 1e-9; L.f = -1; const n1 = L.b - L.a; if (n1 < 2 * minLeaf || L.d >= md) return;
    const base = (L.G * L.G) / (L.H + 1e-12);
    for (let f = 0; f < p; f++) { let G = 0, H = 0, c = 0; for (let t = 0; t < nb[f] - 1; t++) { const z = (off[f] + t) * 3; G += L.h[z]; H += L.h[z + 1]; c += L.h[z + 2]; if (c < minLeaf) continue; if (n1 - c < minLeaf) break; const H2 = L.H - H; if (H < 1e-3 || H2 < 1e-3) continue; const G2 = L.G - G, v = (G * G) / H + (G2 * G2) / H2 - base; if (v > L.gain) { L.gain = v; L.f = f; L.t = t; L.GL = G; L.HL = H; } } }
  };
  for (let it = 0; it < rounds; it++) {
    if (M > 1) for (let i = 0; i < n; i++) { let mx = -Infinity, e = 0; for (let m = 0; m < M; m++) mx = Math.max(mx, S[i * M + m]); for (let m = 0; m < M; m++) e += pr[i * M + m] = Math.exp(S[i * M + m] - mx); for (let m = 0; m < M; m++) pr[i * M + m] /= e; }
    for (let m = 0; m < M; m++) {
      let G = 0, H = 0;
      for (let i = 0; i < n; i++) { idx[i] = i; if (!K) { g[i] = S[i] - y[i]; hs[i] = 1; } else { const q = M > 1 ? pr[i * M + m] : 1 / (1 + Math.exp(-S[i])); g[i] = q - (y[i] === (M > 1 ? m : 1) ? 1 : 0); hs[i] = Math.max(1e-12, q * (1 - q)) * (M > 1 ? M / (M - 1) : 1); } G += g[i]; H += hs[i]; }
      const F = [-1], T = [0], Lc = [-1], Rc = [-1], V = [0], root = { a: 0, b: n, d: 0, G, H, id: 0, h: hist(0, n) }; find(root); const act = [root];
      while (act.length < leaves) {
        let L = null; for (const q of act) if (q.f >= 0 && (!L || q.gain > L.gain)) L = q; if (!L) break;
        const C = B[L.f]; let l = L.a, k = 0; for (let i = L.a; i < L.b; i++) { const v = idx[i]; if (C[v] <= L.t) idx[l++] = v; else tmp[k++] = v; } for (let i = 0; i < k; i++) idx[l + i] = tmp[i];
        const A = { a: L.a, b: l, d: L.d + 1, G: L.GL, H: L.HL, id: F.length }, Z = { a: l, b: L.b, d: L.d + 1, G: L.G - L.GL, H: L.H - L.HL, id: F.length + 1 };
        F[L.id] = L.f; T[L.id] = L.t; Lc[L.id] = A.id; Rc[L.id] = Z.id; for (let q = 0; q < 2; q++) { F.push(-1); T.push(0); Lc.push(-1); Rc.push(-1); V.push(0); }
        const [s, big] = A.b - A.a < Z.b - Z.a ? [A, Z] : [Z, A]; s.h = hist(s.a, s.b); big.h = L.h; for (let i = 0; i < big.h.length; i++) big.h[i] -= s.h[i];
        find(A); find(Z); act.splice(act.indexOf(L), 1, A, Z);
      }
      for (const q of act) { V[q.id] = (-q.G / (q.H + 1e-12)) * lr; for (let i = q.a; i < q.b; i++) S[idx[i] * M + m] += V[q.id]; pool.push(q.h); }
      trees.push({ F: Int32Array.from(F), T: Int32Array.from(T), L: Int32Array.from(Lc), R: Int32Array.from(Rc), V });
    }
    if (it % 25 === 24) await tick(it / rounds);
  }
  return Tt => {
    const C = bn.codes(Tt), Q = new Float64Array(Tt.n * M); for (let i = 0; i < Tt.n; i++) for (let m = 0; m < M; m++) Q[i * M + m] = init[m];
    trees.forEach((t, z) => { const m = z % M; for (let i = 0; i < Tt.n; i++) { let q = 0; while (t.F[q] >= 0) q = C[t.F[q]][i] <= t.T[q] ? t.L[q] : t.R[q]; Q[i * M + m] += t.V[q]; } });
    if (!K) return Q; const P = new Float64Array(Tt.n * K);
    for (let i = 0; i < Tt.n; i++) { if (M === 1) { P[i * 2 + 1] = 1 / (1 + Math.exp(-Q[i])); P[i * 2] = 1 - P[i * 2 + 1]; } else { let mx = -Infinity, e = 0; for (let m = 0; m < M; m++) mx = Math.max(mx, Q[i * M + m]); for (let m = 0; m < M; m++) e += P[i * K + m] = Math.exp(Q[i * M + m] - mx); for (let m = 0; m < M; m++) P[i * K + m] /= e; } }
    return P;
  };
}

/* ---------- 머신러닝 전체 ---------- */
const NAMES = { classification: { lr: 'Logistic Regression', knn: 'K Nearest Neighbor', dt: 'Decision Tree', rf: 'Random Forest', lightgbm: 'Light Gradient Boosting Machine' },
  regression: { lr: 'Linear Regression', knn: 'K Neighbors Regressor', dt: 'Decision Tree Regressor', rf: 'Random Forest Regressor', lightgbm: 'Light Gradient Boosting Machine' } };
const TT = { lr: 0.12, knn: 0.08, dt: 0.06, rf: 0.85, lightgbm: 0.42 };
async function fitModel(id, D, y, K, prm, seed, tick) {
  if (K === 1) return T => new Float64Array(T.n).fill(1); // 클래스가 하나뿐: 언제나 그 클래스
  const r = rng(seed);
  if (id === 'lr') return K ? fitLogistic(D, y, K, prm) : fitLinear(D, y, prm);
  if (id === 'knn') return fitKnn(D, y, K, prm);
  if (id === 'dt') return fitTree(D, y, K, prm, r);
  return id === 'rf' ? fitForest(D, y, K, prm, r, tick) : fitBoost(D, y, K, prm, r, tick);
}
function resample(D, y, K, how, r) { // 클래스 수 맞추기
  const by = range(K).map(k => range(D.n).filter(i => y[i] === k)).filter(a => a.length), sz = by.map(a => a.length), hi = Math.max(...sz), lo = Math.min(...sz);
  const ix = [], syn = [];
  for (const a of by) {
    if (how === 'RandomUnderSampler') { ix.push(...shuffle(a.slice(), r).slice(0, lo)); continue; }
    ix.push(...a);
    if (how !== 'SMOTE' || a.length < 2) { for (let i = a.length; i < hi; i++) ix.push(a[Math.floor(r() * a.length)]); continue; }
    if (a.length === hi) continue;
    const C = { n: a.length, p: D.p, X: new Float64Array(a.length * D.p) }; a.forEach((q, i) => C.X.set(D.X.subarray(q * D.p, (q + 1) * D.p), i * D.p));
    const nn = neighbors(C, 6);
    for (let i = a.length; i < hi; i++) { const q = Math.floor(r() * a.length), z = nn(C.X, q * D.p), t = z.ix[z.i[Math.min(z.n - 1, 1 + Math.floor(r() * 5))]]; syn.push([a[q], a[t], r()]); }
  }
  const n = ix.length + syn.length, X = new Float64Array(n * D.p), Y = new Float64Array(n);
  ix.forEach((q, i) => { X.set(D.X.subarray(q * D.p, (q + 1) * D.p), i * D.p); Y[i] = y[q]; });
  syn.forEach(([a, b, t], i) => { const o = (ix.length + i) * D.p; for (let j = 0; j < D.p; j++) X[o + j] = D.X[a * D.p + j] + t * (D.X[b * D.p + j] - D.X[a * D.p + j]); Y[ix.length + i] = y[a]; });
  return [{ n, p: D.p, X, numeric: D.numeric }, Y];
}
function inliers(D, pct, r) { // Isolation Forest: 함께 봤을 때 쉽게 떨어져 나오는 행 pct만큼을 뺀다
  const { n, p, X } = D, m = Math.min(256, n), s = new Float64Array(n), lim = Math.ceil(Math.log2(m)), c = q => (q <= 1 ? 0 : 2 * (Math.log(q - 1) + 0.5772156649) - (2 * (q - 1)) / q);
  for (let t = 0; t < 100; t++) {
    const grow = (ix, d) => { if (d >= lim || ix.length < 2) return { v: d + c(ix.length) }; const f = Math.floor(r() * p); let lo = Infinity, hi = -Infinity; for (const i of ix) { const v = X[i * p + f]; if (v < lo) lo = v; if (v > hi) hi = v; } if (lo === hi) return { v: d + c(ix.length) }; const z = lo + r() * (hi - lo); return { f, z, l: grow(ix.filter(i => X[i * p + f] < z), d + 1), r: grow(ix.filter(i => X[i * p + f] >= z), d + 1) }; };
    const root = grow(range(m).map(() => Math.floor(r() * n)), 0);
    for (let i = 0; i < n; i++) { let q = root; while (!('v' in q)) q = X[i * p + q.f] < q.z ? q.l : q.r; s[i] += q.v; }
  }
  return range(n).sort((a, b) => s[b] - s[a]).slice(0, Math.max(10, Math.round(n * (1 - pct)))).sort((a, b) => a - b);
}
function mlSetup(spec) {
  const task = spec.dtype === 'Categorical' ? 'classification' : 'regression', cls = task === 'classification', t = target(spec, task), r = rng(SEED);
  let [tr, te] = split(t.rows, Math.min(0.99, Math.max(0.05, spec.ratio)), r, cls ? t.y : null);
  const enc = encoder(spec.cols, tr);
  if (cls) tr = known(tr, t);
  if (spec.outlier === '제외') { const M = enc.matrix(tr); tr = inliers(M, Math.min(0.5, spec.outlierPct || 0.01), rng(SEED + 1)).map(i => tr[i]); }
  if (cls && t.classes.length > 5 && tr.length > MULTI_ROWS) tr = tr.slice(0, MULTI_ROWS);
  const K = cls ? t.classes.length : 0;
  const data = rows => { const D = enc.matrix(rows); D.numeric = enc.numeric; return D; };
  const fitOn = async (rows, id, tick, share) => { // share: 같은 행 묶음으로 여러 모델을 만들 때 준비한 데이터를 나눠 쓴다
    if (!share.D) { let D = data(rows), y = Float64Array.from(rows, i => t.y[i]); if (cls && K > 1 && spec.imbalance !== '없음') [D, y] = resample(D, y, K, spec.imbalance, rng(SEED + 2)); share.D = D; share.y = y; }
    return fitModel(id, share.D, share.y, K, (spec.params || {})[id] || {}, SEED + hash(id), tick);
  };
  return { task, cls, t, tr, te, enc, K, data, fitOn };
}
export async function trainMl(spec, tick = async () => {}) {
  const S = mlSetup(spec), { task, cls, t, tr, te, K } = S, ids = spec.models;
  const sample = te.length > 6000 ? te.slice(0, 6000) : te; // 검증 데이터 평가는 최대 6,000행
  const cv = spec.cvOn !== false, k = Math.max(2, Math.min(Number(spec.folds) || 2, Math.floor(tr.length / 2)));
  const folds = cv ? kfolds(tr, k, rng(SEED + 3), cls && spec.cv === 'stratifiedkfold' ? t.y : null) : [null];
  const measure = (f, rows) => { const P = clean(f(S.data(rows))), y = rows.map(i => t.y[i]); return [cls ? clsMetrics(y, P, K) : regMetrics(y, P), P, y]; };
  const scores = Object.fromEntries(ids.map(i => [i, []])), hold = {}, steps = (cv ? folds.length : 0) + (cls || !cv ? 1 : 0), cost = { lr: 1, knn: 2, dt: 1, rf: 8, lightgbm: 3 }, unit = ids.reduce((a, i) => a + cost[i], 0) * steps; let done = 0;
  const go = async (rows, val, isHold) => {
    const share = {};
    for (const id of ids) {
      const f = await S.fitOn(rows, id, q => tick((done + q * cost[id]) / unit), share), [m, P, y] = measure(f, val);
      if (isHold) { if (cls) hold[id] = holdoutEval(y, P, K, t.classes); if (!cv) scores[id].push(m); } else scores[id].push(m);
      done += cost[id]; await tick(done / unit);
    }
  };
  if (cv) for (let q = 0; q < folds.length; q++) await go(folds.flatMap((f, i) => (i === q ? [] : f)), folds[q]);
  if (cls || !cv) await go(tr, sample, true);
  const rows = ids.map(id => {
    const s = scores[id], keys = Object.keys(s[0]), avg = q => s.reduce((a, x) => a + x[q], 0) / s.length;
    const row = { index: id, model: NAMES[task][id], metrics: Object.fromEntries(keys.map(q => [q, rd(avg(q))])), tt: TT[id], folds: s.map(x => Object.fromEntries(keys.map(q => [q, rd(x[q])]))),
      std: Object.fromEntries(keys.map(q => [q, rd(Math.sqrt(s.reduce((a, x) => a + (x[q] - avg(q)) ** 2, 0) / s.length))])) };
    if (hold[id]) row.holdout = hold[id];
    return row;
  });
  return { type: task, rows };
}
export async function predictorMl(spec, id, tick = async () => {}) {
  const S = mlSetup(spec), f = await S.fitOn(S.tr, id, tick, {});
  return recs => { const T = S.enc.records(recs), P = clean(f(T)); return recs.map((_, i) => (S.cls ? { pred: S.t.classes[argmax(P, i, S.K)] } : { pred: fin(P[i]) })); };
}

/* ---------- 딥러닝 ---------- */
class Net {
  constructor(sizes, o) {
    this.z = sizes; this.o = o; this.t = 0; const r = this.r = rng(o.seed);
    this.W = []; this.B = [];
    for (let l = 0; l + 1 < sizes.length; l++) {
      const a = sizes[l], b = sizes[l + 1], w = new Float64Array(a * b), v = new Float64Array(b), lim = Math.sqrt(6 / (a + b)), sd = Math.sqrt(2 / (a + b));
      for (let i = 0; i < w.length; i++) w[i] = o.legacy ? (2 * r() - 1) * lim : normal(r) * sd;
      if (o.legacy) for (let i = 0; i < b; i++) v[i] = (2 * r() - 1) * lim;
      this.W.push(w); this.B.push(v);
    }
    this.P = [...this.W, ...this.B]; this.G = this.P.map(q => new Float64Array(q.length)); this.m = this.P.map(q => new Float64Array(q.length)); this.v = this.P.map(q => new Float64Array(q.length));
    this.A = sizes.map(n => new Float64Array(n)); this.D = sizes.map(n => new Float64Array(n)); this.on = sizes.map(n => new Int32Array(n)); this.c = new Int32Array(sizes.length);
  }
  fwd(X, o, train) {
    const { z, W, B, A, on, c } = this, a0 = A[0], act = this.o.act, dr = train ? this.o.drop : 0, L = z.length - 1; let k = 0;
    for (let i = 0; i < z[0]; i++) { let v = X[o + i]; if (train && this.o.inDrop && this.o.inDrop[i] && this.r() < this.o.inDrop[i]) v = 0; a0[i] = v; if (v !== 0) on[0][k++] = i; } c[0] = k;
    for (let l = 0; l < L; l++) {
      const w = W[l], n = z[l + 1], q = A[l + 1], a = A[l], s = on[l]; q.set(B[l]);
      for (let e = 0; e < c[l]; e++) { const i = s[e], v = a[i], u = i * n; for (let j = 0; j < n; j++) q[j] += v * w[u + j]; }
      if (l === L - 1) break;
      const s2 = on[l + 1]; k = 0;
      for (let j = 0; j < n; j++) { let v = q[j]; v = act === 'tanh' ? Math.tanh(v) : act === 'sigmoid' ? 1 / (1 + Math.exp(-v)) : v > 0 ? v : 0; if (v !== 0 && dr && this.r() < dr) v = 0; else if (dr) v /= 1 - dr; q[j] = v; if (v !== 0) s2[k++] = j; } c[l + 1] = k;
    }
    const y = A[L]; if (this.o.cls) { let mx = -Infinity, e = 0; for (const v of y) if (v > mx) mx = v; for (let i = 0; i < y.length; i++) e += y[i] = Math.exp(y[i] - mx); for (let i = 0; i < y.length; i++) y[i] /= e; }
    return y;
  }
  back(nb) { // this.D[L]에 출력 오차를 넣은 뒤 호출
    const { z, W, A, D, on, c } = this, act = this.o.act, keep = 1 / (1 - (this.o.drop || 0)), nl = W.length;
    for (let l = nl - 1; l >= 0; l--) {
      const w = W[l], g = this.G[l], gb = this.G[nl + l], n = z[l + 1], d = D[l + 1], dp = D[l], a = A[l], s = on[l];
      for (let j = 0; j < n; j++) gb[j] += d[j]; if (l) dp.fill(0);
      for (let e = 0; e < c[l]; e++) {
        const i = s[e], v = a[i], u = i * n; let t = 0;
        if (l) { for (let j = 0; j < n; j++) { g[u + j] += v * d[j]; t += w[u + j] * d[j]; } const h = v / keep; dp[i] = act === 'tanh' ? t * (1 - h * h) * keep : act === 'sigmoid' ? t * h * (1 - h) * keep : t * (this.o.drop ? keep : 1); } else for (let j = 0; j < n; j++) g[u + j] += v * d[j];
      }
    }
  }
  step(n) {
    const { P, G, m, v } = this, { lr, opt, legacy } = this.o, t = ++this.t, nl = this.W.length; let clip = 1;
    if (opt !== 'adam' && opt !== 'adamw') { let s = 0; for (const g of G) for (const x of g) s += x * x; s = Math.sqrt(s); if (s > 1) clip = 1 / s; if (!Number.isFinite(clip)) clip = 0; } // 발산 방지
    const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t, k = (lr * Math.sqrt(c2)) / c1, ep = 1e-8 * Math.sqrt(c2);
    for (let q = 0; q < P.length; q++) {
      const w = P[q], g = G[q], a = m[q], b = v[q], N = w.length, wd = legacy && q < nl ? 1e-4 / n : 0, dec = opt === 'adamw' && q < nl ? lr * 0.01 : 0;
      if (opt === 'adam' || opt === 'adamw') for (let i = 0; i < N; i++) { const x = g[i] + wd * w[i]; a[i] = 0.9 * a[i] + 0.1 * x; b[i] = 0.999 * b[i] + 0.001 * x * x; w[i] -= (k * a[i]) / (Math.sqrt(b[i]) + ep) + dec * w[i]; }
      else for (let i = 0; i < N; i++) {
        const x = g[i] * clip + wd * w[i];
        if (opt === 'sgd') { a[i] = 0.9 * a[i] - lr * x; w[i] += a[i]; } else if (opt === 'rmsprop') { b[i] = 0.99 * b[i] + 0.01 * x * x; w[i] -= (lr * x) / (Math.sqrt(b[i]) + 1e-8); } else if (opt === 'adagrad') { b[i] += x * x; w[i] -= (lr * x) / (Math.sqrt(b[i]) + 1e-10); } else { b[i] = 0.9 * b[i] + 0.1 * x * x; const u = (Math.sqrt(a[i] + 1e-6) / Math.sqrt(b[i] + 1e-6)) * x; a[i] = 0.9 * a[i] + 0.1 * u * u; w[i] -= lr * u; }
      }
      g.fill(0);
    }
  }
}
// 계산량 한도 안에 들도록 층 너비 → Epoch당 행 수 순서로 줄인다
function plan(p, L, size, out, n, evalN, epochs, batch, act) {
  const k = act === 'relu' ? 0.5 : 1, E = Math.min(epochs, 20); let w = size, rows = n, ev = evalN;
  const par = () => p * w + (L - 1) * w * w + w * out + L * w, cost = () => par() * (rows * 3 * k + ev * k + Math.ceil(rows / batch) * 20), over = () => cost() * E > DL_BUDGET;
  const cut = lo => { while (over() && w > lo) w = Math.max(lo, Math.floor(w * 0.85)); };
  cut(Math.min(size, 96)); while (over() && ev > 1500) ev = Math.max(1500, Math.floor(ev * 0.8)); while (over() && rows > 4000) rows = Math.max(4000, Math.floor(rows * 0.85));
  cut(Math.min(size, 32)); while (over() && rows > 800) rows = Math.max(800, Math.floor(rows * 0.85)); cut(Math.min(size, 8));
  return { w, rows, ev, cost: cost(), par: par() };
}
export async function trainDl(spec, tick = async () => {}, now = () => Date.now()) {
  const task = spec.outType === 'Category' ? 'classification' : 'regression', cls = task === 'classification', t = target(spec, task), r = rng(SEED + 7);
  const strat = cls ? t.y : null, kf = Number(spec.folds) > 1 ? Number(spec.folds) : 0; // fold 수를 2 이상으로 두면 검증(test) 몫을 1/fold로 바꿔 한 번 학습한다
  const [rest, te] = split(t.rows, kf ? 1 - 1 / kf : 0.8, r, strat);
  let [tr, va] = split(rest, 0.875, r, strat); const enc = encoder(spec.cols, tr); if (cls) { tr = known(tr, t); va = va.filter(i => t.y[i] >= 0); if (!va.length) va = tr.slice(0, 20); }
  const K = cls ? t.classes.length : 1, A0 = enc.matrix(tr), S = scaler({ ...A0, numeric: enc.numeric }, true), mat = rows => { const D = enc.matrix(rows); return applyScale(D, S); };
  let mu = 0, sd = 1; const ytr = Float64Array.from(tr, i => t.y[i]);
  if (!cls) { const m = ytr.reduce((a, b) => a + b, 0) / ytr.length; const s = Math.sqrt(ytr.reduce((a, b) => a + (b - m) ** 2, 0) / ytr.length); spec.legacy ? (mu = 0) : ((mu = m), (sd = s || 1)); spec = { ...spec, _sd: Math.sqrt((s * s * ytr.length) / Math.max(1, ytr.length - 1)) || 1 }; }
  const o = spec.outCfg, layers = Math.max(0, Math.round(o.fcLayers)), act = spec.hiddenAct || 'relu', epochs = Math.max(1, Math.round(spec.epochs)), batch = Math.max(1, Math.min(tr.length, Math.round(spec.batch)));
  const L = layers || 1, base = layers ? Math.max(1, Math.round(o.fcSize)) : 8, X = applyScale(A0, S), p = enc.p, pl = plan(p, L, base, K, tr.length, t.rows.length, epochs, batch, act);
  const inDrop = new Float64Array(p); let anyDrop = false; for (const q of enc.parts) if (q.c.drop > 0) { anyDrop = true; inDrop.fill(q.c.drop, q.off, q.off + q.w); }
  const net = new Net([p, ...new Array(L).fill(pl.w), K], { cls, act, drop: layers ? Math.min(0.99, o.dropout || 0) : 0, inDrop: anyDrop ? inDrop : null, lr: spec.lr, opt: spec.optimizer, legacy: !!spec.legacy, seed: spec.seed ?? hash(spec.key || 'dl') });
  const cap = (a, n) => (a.length > n ? a.slice(0, n) : a), evTr = cap(tr, Math.max(300, Math.round((pl.ev * tr.length) / t.rows.length))), evVa = cap(va, Math.max(300, pl.ev)), evTe = cap(te, Math.max(300, pl.ev));
  const parts = [['train', evTr], ['validation', evVa], ['test', evTe]].map(([k, rows]) => [k, mat(rows), rows.map(i => t.y[i])]);
  const run = (Z, n) => { const out = new Float64Array(n * K); for (let i = 0; i < n; i++) { const y = net.fwd(Z, i * p, false); for (let k = 0; k < K; k++) out[i * K + k] = cls ? y[k] : y[k] * sd + mu; } return out; };
  const u = spec.znorm && !cls ? spec._sd : 1, curves = cls ? { loss: {}, accuracy: {} } : { loss: {}, r2: {} };
  for (const q of Object.values(curves)) for (const [k] of parts) q[k] = [];
  const t0 = now(), ord = range(tr.length); let best = Infinity, bad = 0, used = 0, snap = null, stop = false, capped = false;
  for (let e = 0; e < Math.min(epochs, spec.maxEpochs || epochs) && !stop; e++) {
    shuffle(ord, net.r);
    for (let a = 0, b = 0; a < pl.rows; a += batch, b++) {
      const z = Math.min(pl.rows, a + batch), n = z - a, d = net.D[L + 1];
      for (let i = a; i < z; i++) { const q = ord[i], y = net.fwd(X, q * p, true); if (cls) for (let k = 0; k < K; k++) d[k] = (y[k] - (ytr[q] === k ? 1 : 0)) / n; else d[0] = ((y[0] - (ytr[q] - mu) / sd) / n) * (spec.legacy ? 1 : 2); net.back(); }
      net.step(n);
      if (b % 64 === 63) { await tick(Math.min(0.95, (e + a / pl.rows) / Math.min(epochs, 40))); if (now() - t0 > DL_MS) { stop = capped = true; break; } }
    }
    const got = parts.map(([, Z, y]) => { const P = run(Z, y.length); if (!cls) { const m = regMetrics(y, P); return [m.MSE / u / u, m.R2]; } let l = 0, h = 0; y.forEach((v, i) => { l -= Math.log(Math.max(1e-9, v < 0 ? 0 : P[i * K + v])); if (v === argmax(P, i, K)) h++; }); return [l / y.length, h / y.length]; });
    if (got.some(g => !Number.isFinite(g[0]) || !Number.isFinite(g[1]))) { if (snap) net.P.forEach((q, i) => q.set(snap[i])); if (e) break; net.P.forEach(q => { for (let i = 0; i < q.length; i++) q[i] = 0; }); stop = true; e--; continue; } // 값이 발산하면 직전 Epoch까지의 결과로 끝낸다
    snap = pl.par < 60000 ? net.P.map(q => Float64Array.from(q)) : null;
    parts.forEach(([k], i) => { const m = cls ? 'accuracy' : 'r2'; curves.loss[k].push(rd(got[i][0], u !== 1 ? 6 : 5)); curves[m][k].push(rd(got[i][1], 5)); });
    used += pl.cost; const vl = got[1][0]; if (vl < best - 1e-6) { best = vl; bad = 0; } else if (++bad >= spec.earlyStop) break;
    if (e + 1 < epochs && (used > DL_BUDGET * 1.5 || now() - t0 > DL_MS)) { capped = true; break; } // 상한: 그때까지의 결과로 정상 종료
    await tick(Math.min(0.95, (e + 1) / Math.min(epochs, 40)));
  }
  if (!curves.loss.train.length) parts.forEach(([k, Z, y]) => { const P = run(Z, y.length); if (cls) { curves.loss[k].push(rd(Math.log(K), 5)); curves.accuracy[k].push(rd(y.filter((v, i) => v === argmax(P, i, K)).length / y.length, 5)); } else { const m = regMetrics(y, P); curves.loss[k].push(rd(m.MSE / u / u, 6)); curves.r2[k].push(rd(m.R2, 5)); } });
  const yte = parts[2][2], T = parts[2][1], P = run(T, yte.length), res = { type: task, curves, epochs_run: curves.loss.train.length, sims: [] }; if (capped) res.capped = true;
  // 변수 영향도: 입력 컬럼 하나를 섞었을 때 예측이 흔들리는 정도 (검증 행은 계산량에 맞춰 최대 2,000개)
  const nI = Math.min(yte.length, Math.max(100, Math.min(2000, Math.floor(6e8 / (pl.par * enc.parts.length))))), out = spec.y.name, ri = rng(SEED + 9), imp = {}, dv = {};
  for (const q of enc.parts) {
    const Z = T.slice(0, nI * p), pm = shuffle(range(nI), ri); for (let i = 0; i < nI; i++) for (let j = q.off; j < q.off + q.w; j++) Z[i * p + j] = T[pm[i] * p + j];
    const Q = run(Z, nI); dv[q.c.name] = Array.from(Q, (v, i) => Math.abs(v - P[i]));
  }
  await tick(0.98);
  const rank = f => enc.parts.map(q => [q.c.name, rd(f(dv[q.c.name]))]).sort((a, b) => b[1] - a[1]), yI = yte.slice(0, nI);
  if (cls) t.classes.forEach((c, k) => { const rows = range(nI).filter(i => yI[i] === k); imp[`${out}_${c}`] = rank(d => (rows.length ? rows.reduce((a, i) => a + d[i * K + k], 0) / rows.length : 0)); });
  else { const all = t.rows.map(i => t.y[i]), m = all.reduce((a, b) => a + b, 0) / all.length, s = Math.sqrt(all.reduce((a, b) => a + (b - m) ** 2, 0) / all.length) || 1; imp[out] = rank(d => d.reduce((a, b) => a + b, 0) / nI / s); }
  res.importance = imp;
  if (cls) {
    const n = yte.length, pred = range(n).map(i => argmax(P, i, K)), cm = confusion(yte, pred, K), s = statsOf(cm, n), loss = curves.loss.test.at(-1), lab = t.classes.map(String);
    const overall = { avg_f1_score_macro: s.fm, avg_f1_score_micro: s.acc, avg_f1_score_weighted: s.fw, avg_precision_macro: s.pm, avg_precision_micro: s.acc, avg_precision_weighted: s.pw, avg_recall_macro: s.rm, avg_recall_micro: s.acc, avg_recall_weighted: s.rw, kappa_score: s.kappa, token_accuracy: s.acc };
    const per = { '<UNK>': { accuracy: 1, f1_score: 0, precision: 0, recall: 0, support: 0 } };
    lab.forEach((c, i) => { const tp = cm[i][i], fn = cm[i].reduce((a, b) => a + b, 0) - tp, fp = cm.reduce((a, q) => a + q[i], 0) - tp, tn = n - tp - fn - fp, pr = tp + fp ? tp / (tp + fp) : 0, rc = tp + fn ? tp / (tp + fn) : 0;
      per[c] = { accuracy: (tp + tn) / n, f1_score: pr + rc ? (2 * pr * rc) / (pr + rc) : 0, false_negatives: fn, false_positives: fp, precision: pr, recall: rc, specificity: tn + fp ? tn / (tn + fp) : 0, true_negatives: tn, true_positives: tp }; });
    Object.assign(res, { metrics: { accuracy: rd(s.acc), loss }, confusion: cm.slice(0, K).map(q => q.slice(0, K)), labels: lab,
      text: `===== ${out} =====\naccuracy: ${s.acc}\nhits_at_k: 1.0\nloss: ${loss}\noverall_stats: ${JSON.stringify(overall, null, 1)}\nper_class_stats: ${JSON.stringify(per, null, 1)}\n\n===== combined =====\nloss: ${loss}\n` });
  } else {
    const m = regMetrics(yte, P), mse = m.MSE / u / u, mae = m.MAE / u;
    Object.assign(res, { metrics: { r2: rd(m.R2), mean_absolute_error: rd(mae), loss: rd(mse) },
      text: `===== ${out} =====\nloss: ${mse}\nmean_absolute_error: ${mae}\nmean_absolute_percentage_error: ${m.MAPE}\nmean_squared_error: ${mse}\nr2: ${m.R2}\nroot_mean_squared_error: ${Math.sqrt(mse)}\n\n===== combined =====\nloss: ${mse}\n` });
  }
  const predict = recs => { const Z = applyScale(enc.records(recs), S), Q = run(Z, recs.length); return recs.map((_, i) => { if (!cls) return { pred: fin(Q[i]) }; const k = argmax(Q, i, K); return { pred: t.classes[k], proba: Q[i * K + k], probs: Object.fromEntries(lab(t.classes).map((c, j) => [c, Q[i * K + j]])) }; }); };
  // 보정용 거리: 입력 두 개가 얼마나 다른지(표준화한 단위)
  const dist = (a, b) => { const Z = applyScale(enc.records([a, b]), S); let d = 0; for (let j = 0; j < p; j++) d += (Z[j] - Z[p + j]) ** 2; return d; };
  return { result: res, predict, dist };
}
const lab = c => c.map(String);

/* ---------- 작업 처리 (워커·메인 공용) ---------- */
const cache = new Map(); // 최근에 학습한 모델: 시뮬레이션·예측을 바로 할 수 있게 둔다
const keep = (k, v) => { cache.delete(k); cache.set(k, v); if (cache.size > 6) cache.delete(cache.keys().next().value); };
export async function runJob(job, tick) {
  const s = job.spec;
  if (job.op === 'ml') return trainMl(s, tick);
  if (job.op === 'dl') { const m = await trainDl(s, tick); keep(s.key, m); return m.result; }
  if (job.op === 'predict') {
    const k = s.kind === 'dl' ? s.key : `${s.key}|${job.model}`; let m = cache.get(k);
    if (!m) { m = s.kind === 'dl' ? await trainDl(s, tick) : { predict: await predictorMl(s, job.model, tick) }; keep(k, m); }
    const out = m.predict(job.rows), ref = job.anchors || [];
    if (ref.length) anchor(m, job.rows, out, ref);
    return out;
  }
  throw new Error('unknown job');
}
// 미리 계산한 시뮬레이션 값(anchors)과의 차이를 가까운 정도에 따라 더해, 그 입력에서는 미리 계산한 값과 이어지게 한다
function anchor(m, rows, out, ref) {
  const mine = m.predict(ref.map(a => a.inputs)), lg = q => Math.log(Math.min(1 - 1e-6, Math.max(1e-6, q)));
  rows.forEach((r, i) => {
    const w = ref.map(a => 1 / (m.dist(r, a.inputs) + 1e-9)), sw = w.reduce((a, b) => a + b, 0), o = out[i];
    if (!o.probs) { o.pred += ref.reduce((a, q, j) => a + (w[j] / sw) * (q.pred - mine[j].pred), 0); return; }
    const ks = Object.keys(o.probs), z = ks.map(k => lg(o.probs[k]) + ref.reduce((a, q, j) => a + (w[j] / sw) * (lg((q.probs || {})[k] ?? mine[j].probs[k]) - lg(mine[j].probs[k])), 0));
    const e = z.map(Math.exp), t = e.reduce((a, b) => a + b, 0), b = e.indexOf(Math.max(...e)), names = Object.keys(mine[0].probs);
    const orig = [...ref, ...mine, ...out].find(q => String(q.pred) === names[b]);
    ks.forEach((k, j) => { o.probs[k] = e[j] / t; }); o.proba = e[b] / t; o.pred = orig ? orig.pred : names[b];
  });
}
