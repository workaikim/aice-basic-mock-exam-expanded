import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { toDataset } from '../../assets/js/core/csv.js';
import { colStats, corrMatrix, boxStats, histogram } from '../../assets/js/core/stats.js';
import { applyOp, opsSignature, opToken, kbinsTransform } from '../../assets/js/core/ops.js';
import { mlKey, dlKey } from '../../assets/js/core/keys.js';

const root = new URL('../../', import.meta.url);
const load = n => toDataset('d', readFileSync(new URL(`rounds/round${n}/data.csv`, root), 'utf8'));
const fx = name => JSON.parse(readFileSync(new URL(`tests/fixtures/${name}`, root), 'utf8'));

function close(a, b, path) {
  if (a === null || b === null || a === undefined || b === undefined) {
    assert.equal(a ?? null, b ?? null, path); return;
  }
  if (typeof b === 'number') {
    const tol = 1e-9 * Math.max(1, Math.abs(b));
    assert.ok(Math.abs(a - b) <= tol, `${path}: ${a} vs ${b}`);
  } else if (Array.isArray(b)) {
    assert.equal(a.length, b.length, path);
    b.forEach((x, i) => close(a[i], x, `${path}[${i}]`));
  } else if (typeof b === 'object') {
    for (const k of Object.keys(b)) close(a[k], b[k], `${path}.${k}`);
  } else assert.equal(a, b, path);
}

const ROUNDS = JSON.parse(readFileSync(new URL('rounds/index.json', root), 'utf8')).map(r => r.r);
for (const n of ROUNDS) {
  test(`round${n} 컬럼 통계가 pandas와 일치 (전체·앞 1000행)`, () => {
    const ds = load(n), f = fx(`round${n}_stats.json`);
    for (const c of ds.columns) {
      close(colStats(ds.data[c.name], c.dtype), f.all[c.name], `${c.name}.all`);
      close(colStats(ds.data[c.name].slice(0, 1000), c.dtype), f.head1000[c.name], `${c.name}.head`);
    }
  });
  test(`round${n} 상관·박스 통계 일치`, () => {
    const ds = load(n), f = fx(`round${n}_stats.json`);
    const num = ds.columns.filter(c => c.dtype !== 'object').map(c => c.name);
    close(corrMatrix(ds.data, num), f.corr, 'corr');
    for (const c of num) close(boxStats(ds.data[c]), f.box[c], `box.${c}`);
  });
  test(`round${n} 분포차트 구간이 pandas와 일치`, () => {
    const ds = load(n), f = fx(`round${n}_stats.json`);
    for (const c of Object.keys(f.hist)) close(histogram(ds.data[c]), f.hist[c], `hist.${c}`);
  });
  test(`round${n} 가공 순서 전체 적용 결과가 pandas와 일치`, () => {
    const f = fx(`round${n}_proc.json`);
    let ds = load(n);
    for (const op of f.ops) ds = applyOp(ds, op);
    assert.equal(ds.rows, f.rows);
    assert.deepEqual(ds.columns.map(c => c.name), f.columns);
    for (const c of ds.columns) close(colStats(ds.data[c.name], c.dtype), f.stats[c.name], `proc.${c.name}`);
    for (const c of Object.keys(f.box)) close(boxStats(ds.data[c]), f.box[c], `proc.box.${c}`);
  });
  test(`round${n} dtype 추론이 pandas와 일치`, () => {
    const ds = load(n), f = fx(`round${n}_stats.json`);
    for (const c of ds.columns) assert.equal(c.dtype, f.dtypes[c.name] === 'str' ? 'object' : f.dtypes[c.name], c.name);
  });
}

test('가공 연산 결과가 pandas와 일치', () => {
  const ds = load(3);
  for (const item of fx('ops.json')) {
    const out = applyOp(ds, item.op);
    if (item.rows !== undefined) { assert.equal(out.rows, item.rows, JSON.stringify(item.op)); continue; }
    const added = out.columns.map(c => c.name).filter(n => !ds.columns.some(c => c.name === n));
    assert.deepEqual(added, item.new);
    for (const c of item.new) close(out.data[c].slice(0, 40), item.values[c], c);
  }
});

test('같은 처리 재적용 시 컬럼 중복 없음', () => {
  const op = { type: 'impute', col: 'income', strategy: 'mean' };
  const once = applyOp(load(3), op), twice = applyOp(once, op);
  assert.equal(once.columns.length, twice.columns.length);
});

test('전부 결측인 컬럼·작은 범위에서도 throw 없음', () => {
  const s = colStats([null, null, null], 'float64');
  assert.equal(s.mean, null); assert.equal(s.missing, 3);
  assert.doesNotThrow(() => colStats([5], 'float64'));
});

test('새 가공 연산 토큰 (pyops._op_param 과 동일)', () => {
  assert.equal(opToken({ type: 'filter', col: 'x', method: 'iqr', mult: 3 }), 'filter:x:iqr@3');
  assert.equal(opToken({ type: 'filter', col: 'x', method: 'iqr' }), 'filter:x:iqr');
  assert.equal(opToken({ type: 'filter', col: 'x', method: 'percentile', lower: 0.05, upper: 0.99 }), 'filter:x:percentile@0.05-0.99');
  assert.equal(opToken({ type: 'kbins', col: 'x', strategy: 'uniform', n_bins: 10 }), 'kbins:x:uniform@10');
  assert.equal(opToken({ type: 'numeric', col: 'x', strategy: 'sqrt' }), 'numeric:x:sqrt');
});

test('kbins: 결측이 있으면 오류, uniform 구간 번호', () => {
  assert.throws(() => kbinsTransform([1, null, 3], 'uniform', 5));
  assert.deepEqual(kbinsTransform([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 'uniform', 10), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9]);
});

test('ops 서명', () => {
  assert.equal(opsSignature([]), 'raw');
  assert.equal(opsSignature([{ type: 'impute', col: 'x', strategy: 'mean' }, { type: 'scale', col: 'x', method: 'minmax' }]),
    'impute:x:mean|scale:x:minmax');
});

test('학습 키가 Python과 바이트 단위 동일', () => {
  const all = ROUNDS.flatMap(n => { try { return fx(`keys_r${n}.json`); } catch { return []; } });
  assert.ok(all.length > 0);
  for (const k of all) {
    assert.equal(k.kind === 'ml' ? mlKey(k.cfg) : dlKey(k.cfg), k.key);
  }
});
