import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { toDataset } from '../../assets/js/core/csv.js';
import { colStats, corrMatrix, boxStats, histogram } from '../../assets/js/core/stats.js';
import { applyOp, opsSignature, opToken, kbinsTransform } from '../../assets/js/core/ops.js';
import { mlKey, dlKey } from '../../assets/js/core/keys.js';
import { applyOps } from '../../assets/js/sim/store.js';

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

test('가공 내역 순서가 어긋나도 화면이 멈추지 않는다', () => {
  const raw = toDataset('d', 'id,x,k\n1,1,a\n2,,\n3,3,b\n4,4,b\n');
  const im = (col, strategy) => ({ type: 'impute', col, strategy }), oe = { type: 'encode', col: 'k_IM', method: 'ordinal' };
  const names = r => r.columns.slice(3).map(c => c.name);
  // 앞 단계를 다시 적용해 뒤로 밀린 경우: 재료가 생긴 다음 이어서 적용
  let r = applyOps(raw, [oe, im('k', 'most_frequent')]);
  assert.deepEqual(names(r), ['k_IM', 'k_IM_OE']);
  assert.deepEqual(r.ops.map(o => o.type), ['impute', 'encode']);
  assert.deepEqual(r.data.k_IM_OE, [0, 1, 1, 1]);
  // 잘못 만든 컬럼을 삭제하고 다시 만든 경우: 새 컬럼은 남는다
  r = applyOps(raw, [{ type: 'drop', col: 'x_IM' }, im('x', 'median')]);
  assert.deepEqual(names(r), ['x_IM']);
  assert.equal(r.data.x_IM[1], 3);
  // 파생 컬럼을 지운 뒤 재료를 다시 만들어도 지운 컬럼은 되살아나지 않는다
  assert.deepEqual(names(applyOps(raw, [oe, { type: 'drop', col: 'k_IM_OE' }, im('k', 'most_frequent')])), ['k_IM']);
  // 끝내 적용할 수 없는 단계는 뺀다
  assert.deepEqual(applyOps(raw, [oe]).ops, []);
  // 고유값이 너무 많은 컬럼의 원-핫 인코딩은 거절한다
  const big = toDataset('d', 'id\n' + Array.from({ length: 1000 }, (_, i) => `S${i}`).join('\n') + '\n');
  assert.throws(() => applyOp(big, { type: 'encode', col: 'id', method: 'onehot' }), e => e.categories === 1000);
});
