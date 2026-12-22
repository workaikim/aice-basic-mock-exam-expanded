// pandas/numpy/plotly 규칙과 같은 통계 계산 (tools/pyops.py 와 1:1 대응)

export const isNull = v => v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));
export const nonNull = arr => arr.filter(v => !isNull(v));

export function quantileSorted(v, p) {
  if (!v.length) return null;
  const h = (v.length - 1) * p, lo = Math.floor(h);
  if (lo + 1 >= v.length) return v[v.length - 1];
  return v[lo] + (h - lo) * (v[lo + 1] - v[lo]);
}

function cmp(a, b) { return a < b ? -1 : a > b ? 1 : 0; }

export function top5(values) {
  const size = values.length, m = new Map();
  for (const v of values) if (!isNull(v)) m.set(v, (m.get(v) || 0) + 1);
  return [...m.entries()]
    .sort((a, b) => (b[1] - a[1]) || cmp(a[0], b[0]))
    .slice(0, 5)
    .map(([v, c]) => [v, c, (c / size) * 100]);
}

export function mean(v) { let s = 0; for (const x of v) s += x; return v.length ? s / v.length : null; }

export function colStats(values, dtype) {
  const size = values.length, nn = nonNull(values);
  const distinct = new Set(nn).size, missing = size - nn.length;
  const d = {
    size, distinct, distinct_pct: size ? (distinct / size) * 100 : null,
    missing, missing_pct: size ? (missing / size) * 100 : null, top5: top5(values),
  };
  if (dtype === 'object') return d;
  const v = nn.slice().sort((a, b) => a - b), n = v.length;
  const mu = mean(v);
  let m2 = 0, m3 = 0, sum = 0, zeros = 0;
  for (const x of v) { const a = x - mu; m2 += a * a; m3 += a * a * a; sum += x; if (x === 0) zeros++; }
  const q = p => quantileSorted(v, p);
  Object.assign(d, {
    zeros, zeros_pct: size ? (zeros / size) * 100 : null,
    mean: mu, median: q(0.5), sum,
    sd: n > 1 ? Math.sqrt(m2 / (n - 1)) : null,
    skewness: n > 2 ? (m2 === 0 ? 0 : ((n * Math.sqrt(n - 1)) / (n - 2)) * (m3 / Math.pow(m2, 1.5))) : null,
    minimum: n ? v[0] : null, maximum: n ? v[n - 1] : null,
    min: n ? v[0] : null, p5: q(0.05), q1: q(0.25), q3: q(0.75), p95: q(0.95), max: n ? v[n - 1] : null,
  });
  return d;
}

export function pearson(x, y) {
  const xs = [], ys = [];
  for (let i = 0; i < x.length; i++) if (!isNull(x[i]) && !isNull(y[i])) { xs.push(x[i]); ys.push(y[i]); }
  const n = xs.length; if (n < 2) return null;
  const mx = mean(xs), my = mean(ys);
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { const a = xs[i] - mx, b = ys[i] - my; sxy += a * b; sxx += a * a; syy += b * b; }
  return sxx && syy ? sxy / Math.sqrt(sxx * syy) : null;
}

export function corrMatrix(data, cols) {
  const out = {};
  for (const a of cols) { out[a] = {}; for (const b of cols) out[a][b] = a === b ? 1 : pearson(data[a], data[b]); }
  return out;
}

// 박스차트 분위수 = Plotly.js Lib.interp (위치 p*n - 0.5). 차트 툴팁에 보이는 값과 같다.
export function plotlyQuantileSorted(v, p) {
  const n = v.length, pos = p * n - 0.5;
  if (pos < 0) return v[0];
  if (pos > n - 1) return v[n - 1];
  const lo = Math.floor(pos), frac = pos - lo;
  return frac * v[Math.ceil(pos)] + (1 - frac) * v[lo];
}

export function boxStats(values) {
  const v = nonNull(values).slice().sort((a, b) => a - b);
  if (!v.length) return null;
  const q1 = plotlyQuantileSorted(v, 0.25), median = plotlyQuantileSorted(v, 0.5), q3 = plotlyQuantileSorted(v, 0.75);
  const iqr = q3 - q1, eps = 1e-9 * Math.max(1, Math.abs(q1 - 1.5 * iqr), Math.abs(q3 + 1.5 * iqr));
  const lo = q1 - 1.5 * iqr - eps, hi = q3 + 1.5 * iqr + eps;
  return {
    q1, median, q3,
    lowerfence: v.find(x => x >= lo), upperfence: [...v].reverse().find(x => x <= hi),
    min: v[0], max: v[v.length - 1],
  };
}

// iqr_filter(데이터 가공)는 AIDU 서버의 pandas 분위수((n-1)*p)를 쓴다 — 박스차트와 다름
export function iqrBounds(values, mult = 1.5) {
  const v = nonNull(values).slice().sort((a, b) => a - b);
  const q1 = quantileSorted(v, 0.25), q3 = quantileSorted(v, 0.75), iqr = q3 - q1;
  return [q1 - mult * iqr, q3 + mult * iqr];
}

// 히스토그램: 약 40구간, 구간폭은 1·2·2.5·5×10^k 중 가장 가까운 값. 구간은 [start+i*w, start+(i+1)*w)
export function niceWidth(range, target = 40) {
  if (!(range > 0)) return 1;
  const raw = range / target, k = Math.floor(Math.log10(raw)), base = raw / Math.pow(10, k);
  const step = [1, 2, 2.5, 5, 10].find(s => s >= base) ?? 10;
  return step * Math.pow(10, k);
}

export function histogram(values, target = 40) {
  const v = nonNull(values);
  if (!v.length) return { start: 0, width: 1, counts: [] };
  let lo = Infinity, hi = -Infinity;
  for (const x of v) { if (x < lo) lo = x; if (x > hi) hi = x; }
  const width = niceWidth(hi - lo, target);
  const start = Math.floor(lo / width) * width;
  const n = Math.max(1, Math.floor((hi - start) / width) + 1);
  const counts = new Array(n).fill(0);
  for (const x of v) counts[Math.min(n - 1, Math.floor((x - start) / width + 1e-9))]++;
  return { start, width, counts };
}
