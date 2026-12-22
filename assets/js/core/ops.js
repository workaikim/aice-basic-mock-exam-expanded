// AIDU 데이터 가공 연산 (tools/pyops.py apply_op 과 동일 규칙). 데이터셋은 불변으로 다룬다.
import { isNull, nonNull, mean, quantileSorted, top5, iqrBounds } from './stats.js';

export const SUFFIX = { impute: '_IM', minmax: '_MS', standard: '_SS', quantile: '_QT1', ordinal: '_OE', sqrt: '_SQRT', kbins: '_KD2' };

function withColumn(ds, name, dtype, values) {
  const columns = ds.columns.some(c => c.name === name)
    ? ds.columns.map(c => (c.name === name ? { name, dtype } : c))
    : [...ds.columns, { name, dtype }];
  return { ...ds, columns, data: { ...ds.data, [name]: values } };
}

function filterRows(ds, keep) {
  const data = {};
  for (const c of ds.columns) data[c.name] = ds.data[c.name].filter((_, i) => keep[i]);
  return { ...ds, data, rows: keep.filter(Boolean).length };
}

function interp(x, xp, fp) { // numpy.interp
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
  return fp[lo] + ((fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])) * (x - xp[lo]);
}

export function quantileTransform(values, nQuantiles = 10) {
  const v = nonNull(values).slice().sort((a, b) => a - b);
  const n = Math.min(nQuantiles, v.length);
  const refs = Array.from({ length: n }, (_, i) => (n === 1 ? 0 : i / (n - 1)));
  const qs = refs.map(r => quantileSorted(v, r));
  const nqs = qs.map(q => -q).reverse(), nrefs = refs.map(r => -r).reverse();
  return values.map(x => (isNull(x) ? null
    : Math.min(1, Math.max(0, 0.5 * (interp(x, qs, refs) - interp(-x, nqs, nrefs))))));
}

// sklearn KBinsDiscretizer(encode='ordinal') 재현: 구간 번호 0..n_bins-1 (결측 행이 있으면 오류)
export function kbinsTransform(values, strategy = 'quantile', nBins = 5) {
  if (values.some(isNull)) throw new Error('kbins: missing');
  const v = values.slice().sort((a, b) => a - b), lo = v[0], hi = v[v.length - 1];
  let edges;
  if (strategy === 'uniform') {
    const step = (hi - lo) / nBins;
    edges = Array.from({ length: nBins + 1 }, (_, i) => (i === nBins ? hi : lo + i * step));
  } else {
    const raw = Array.from({ length: nBins + 1 }, (_, i) => quantileSorted(v, i / nBins));
    edges = raw.filter((e, i) => i === 0 || e - raw[i - 1] > 1e-8);
  }
  const inner = edges.slice(1, -1);
  return values.map(x => { let k = 0; while (k < inner.length && inner[k] <= x) k++; return k; });
}

export function mostFrequent(values) { const t = top5(values); return t.length ? t[0][0] : null; }

export function colDtype(ds, col) { return ds.columns.find(c => c.name === col).dtype; }

// 번호·ID처럼 고유값이 아주 많은 컬럼을 원-핫 인코딩하면 컬럼이 수만 개 생겨 브라우저가 멈춘다
export const MAX_ONEHOT = 300;

export function applyOp(ds, op) {
  const { type, col } = op, s = ds.data[col], dtype = colDtype(ds, col);
  if (type === 'impute') {
    let fill;
    const nn = nonNull(s);
    if (op.strategy === 'mean') fill = mean(nn);
    else if (op.strategy === 'median') fill = quantileSorted(nn.slice().sort((a, b) => a - b), 0.5);
    else if (op.strategy === 'most_frequent') fill = mostFrequent(s);
    else fill = op.fill ?? (dtype === 'object' ? 'missing' : 0);
    const out = s.map(v => (isNull(v) ? fill : v));
    const outType = dtype; // pandas fillna는 dtype 유지
    return withColumn(ds, col + SUFFIX.impute, outType, out);
  }
  if (type === 'scale') {
    const nn = nonNull(s);
    if (op.method === 'minmax') {
      let lo = Infinity, hi = -Infinity; for (const x of nn) { if (x < lo) lo = x; if (x > hi) hi = x; }
      return withColumn(ds, col + SUFFIX.minmax, 'float64', s.map(v => (isNull(v) ? null : (v - lo) / (hi - lo))));
    }
    const mu = mean(nn); let ss = 0; for (const x of nn) ss += (x - mu) ** 2;
    const sd = Math.sqrt(ss / nn.length);
    return withColumn(ds, col + SUFFIX.standard, 'float64', s.map(v => (isNull(v) ? null : (v - mu) / sd)));
  }
  if (type === 'quantile') return withColumn(ds, col + SUFFIX.quantile, 'float64', quantileTransform(s, op.n_quantiles ?? 10));
  if (type === 'numeric') return withColumn(ds, col + SUFFIX.sqrt, 'float64', s.map(v => (isNull(v) || v < 0 ? null : Math.sqrt(v))));
  if (type === 'kbins') return withColumn(ds, col + SUFFIX.kbins, 'float64', kbinsTransform(s, op.strategy, op.n_bins ?? 5));
  if (type === 'encode') {
    const cats = [...new Set(nonNull(s))].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    if (op.method === 'ordinal') {
      const idx = new Map(cats.map((c, i) => [c, i]));
      return withColumn(ds, col + SUFFIX.ordinal, 'float64', s.map(v => (isNull(v) ? null : idx.get(v))));
    }
    if (cats.length > MAX_ONEHOT) throw Object.assign(new Error('onehot: too many categories'), { categories: cats.length });
    let out = ds;
    for (const c of cats) out = withColumn(out, `${col}_${c}`, 'float64', s.map(v => (isNull(v) ? null : v === c ? 1 : 0)));
    return out;
  }
  if (type === 'filter') {
    if (op.method === 'missing') return filterRows(ds, s.map(v => !isNull(v)));
    if (op.method === 'percentile') {
      const v = nonNull(s).slice().sort((a, b) => a - b), lo = quantileSorted(v, op.lower ?? 0.01), hi = quantileSorted(v, op.upper ?? 0.99);
      return filterRows(ds, s.map(x => isNull(x) || (x >= lo && x <= hi)));
    }
    const [lo, hi] = iqrBounds(s, op.mult ?? 1.5);
    return filterRows(ds, s.map(v => isNull(v) || (v >= lo && v <= hi)));
  }
  if (type === 'drop') {
    const data = { ...ds.data }; delete data[col];
    return { ...ds, columns: ds.columns.filter(c => c.name !== col), data };
  }
  throw new Error('unknown op ' + type);
}

function opParam(op) {
  if (op.type === 'filter' && op.method === 'iqr' && (op.mult ?? 1.5) !== 1.5) return `iqr@${Number(op.mult)}`;
  if (op.type === 'filter' && op.method === 'percentile') return `percentile@${Number(op.lower ?? 0.01)}-${Number(op.upper ?? 0.99)}`;
  if (op.type === 'kbins') return `${op.strategy}@${op.n_bins ?? 5}`;
  return op.strategy || op.method || String(op.n_quantiles ?? '');
}

export function opToken(op) {
  const param = opParam(op);
  return `${op.type}:${op.col}:${param}`;
}

export function opsSignature(ops) { return ops.length ? ops.map(opToken).join('|') : 'raw'; }

export function produced(op) {
  const { type: t, col: c } = op;
  if (t === 'filter') return null;
  if (t === 'drop') return []; // 컬럼 삭제: 학습 키에 영향 없음
  if (t === 'impute') return [c + SUFFIX.impute];
  if (t === 'scale') return [c + (op.method === 'minmax' ? SUFFIX.minmax : SUFFIX.standard)];
  if (t === 'quantile') return [c + SUFFIX.quantile];
  if (t === 'numeric') return [c + SUFFIX.sqrt];
  if (t === 'kbins') return [c + SUFFIX.kbins];
  if (t === 'encode' && op.method === 'ordinal') return [c + SUFFIX.ordinal];
  return [c + '_*'];
}

// 학습 키용 서명 (tools/pyops.py relevant_sig 와 동일)
export function relevantSig(ops, cols) {
  const set = new Set(cols), toks = new Set();
  for (const o of ops) {
    const p = produced(o);
    const hit = p === null || p.some(x => (x.endsWith('*') ? [...set].some(c => c.startsWith(x.slice(0, -1))) : set.has(x)));
    if (hit) toks.add(opToken(o));
  }
  return toks.size ? [...toks].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)).join('|') : 'raw';
}
