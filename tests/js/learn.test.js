import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { trainMl, trainDl, runJob } from '../../assets/js/core/learn.js';
import { toDataset } from '../../assets/js/core/csv.js';
import { applyOp } from '../../assets/js/core/ops.js';
import { applyOps } from '../../assets/js/sim/store.js';

const root = new URL('../../', import.meta.url);
const json = p => JSON.parse(readFileSync(new URL(p, root), 'utf8'));
const seq = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const col = (name, values, cat = false) => ({ name, values, cat });
const ML = { ratio: 0.7, cv: 'kfold', folds: 3, imbalance: '없음', outlier: '포함', models: ['lr', 'knn', 'dt', 'rf', 'lightgbm'] };
const DL = { epochs: 6, batch: 16, earlyStop: 5, optimizer: 'adam', lr: 0.01, folds: 1, outCfg: { fcLayers: 1, fcSize: 8, dropout: 0.1 } };
const finite = (o, path = '') => { if (typeof o === 'number') assert.ok(Number.isFinite(o), path); else if (o && typeof o === 'object') for (const k of Object.keys(o)) finite(o[k], `${path}.${k}`); else assert.notEqual(o, null, path); };
const X = seq(200, i => (i * 37) % 101), Z = seq(200, i => ['a', 'b', 'c'][i % 3]);

test('직접 학습한 결과의 모양이 미리 계산한 결과와 같고, 같은 설정이면 같은 값이 나온다', async () => {
  const shape = o => (Array.isArray(o) ? 'array' : o && typeof o === 'object' ? Object.fromEntries(Object.keys(o).sort().map(k => [k, typeof o[k]])) : typeof o);
  for (const [r, dtype, outType] of [[13, 'Numeric', 'Numerical'], [14, 'Categorical', 'Category']]) {
    const y = { name: 'y', values: seq(200, i => (dtype === 'Numeric' ? X[i] * 2 + (i % 5) : X[i] > 50 ? '합격' : '재검사')) }, cols = [col('x', X), col('z', Z, true)];
    const a = await trainMl({ ...ML, dtype, cols, y }), b = await trainMl({ ...ML, dtype, cols, y });
    assert.deepEqual(a, b); finite(a);
    const ref = Object.values(json(`rounds/round${r}/ml.json`))[0].rows[1], got = a.rows[1];
    assert.deepEqual(shape(got), shape(ref)); assert.deepEqual(shape(got.metrics), shape(ref.metrics));
    if (ref.holdout) assert.deepEqual(shape(got.holdout), shape(ref.holdout));
    const d = (await trainDl({ ...DL, outType, cols, y, key: 'k' })).result, dref = Object.values(json(`rounds/round${r}/dl.json`))[0]; finite(d);
    assert.deepEqual(shape(d), shape(dref)); assert.deepEqual(shape(d.curves), shape(dref.curves)); assert.deepEqual(shape(d.metrics), shape(dref.metrics));
  }
});

test('틀린 설정·이상한 데이터로도 학습이 예외 없이 끝난다', async () => {
  const ids = seq(200, i => `S${i}`), y = { name: 'y', values: seq(200, i => (i % 9 ? X[i] : null)) };
  const cols = [col('id', ids, true), col('null', seq(200, () => null)), col('gap', seq(200, i => (i % 4 ? i : null))), col('num', X, true), col('z', Z, false)];
  for (const dtype of ['Numeric', 'Categorical']) for (const imbalance of dtype === 'Numeric' ? ['없음'] : ['SMOTE', 'RandomUnderSampler']) finite(await trainMl({ ...ML, dtype, imbalance, outlier: '제외', outlierPct: 0.5, cols, y }));
  for (const outType of ['Numerical', 'Category']) for (const optimizer of ['adam', 'sgd', 'adadelta']) finite((await trainDl({ ...DL, outType, optimizer, lr: 1, cols, y })).result);
  finite(await trainMl({ ...ML, dtype: 'Categorical', cols: [col('x', X)], y: { name: 'y', values: seq(200, () => 1) } }));
  // 값이 거의 다 다른 숫자 컬럼을 분류 타깃으로 고른 경우(학습에 남는 행이 거의 없다)
  const u = { name: 'y', values: seq(2000, i => i / 7) }, cu = [col('x', seq(2000, i => i % 13))];
  for (const imbalance of ['없음', 'RandomOverSampler']) finite(await trainMl({ ...ML, ratio: 0.1, dtype: 'Categorical', imbalance, cols: cu, y: u }));
  finite((await trainDl({ ...DL, outType: 'Category', cols: cu, y: u })).result);
  await assert.rejects(trainMl({ ...ML, dtype: 'Numeric', cols: [col('x', X)], y: { name: 'y', values: Z } }), e => e.code === 'type');
  await assert.rejects(trainMl({ ...ML, dtype: 'Numeric', cols: [col('x', [])], y: { name: 'y', values: [] } }), e => e.code === 'rows');
});

test('시뮬레이션: 빈칸·처음 보는 범주에도 답하고, 미리 계산한 값과는 이어진다', async () => {
  const spec = { ...DL, kind: 'dl', key: 'sim', outType: 'Numerical', cols: [col('x', X), col('z', Z, true)], y: { name: 'y', values: X } };
  const anchors = [{ inputs: { x: 10, z: 'a' }, pred: 77 }];
  const out = await runJob({ op: 'predict', spec, anchors, rows: [{ x: 10, z: 'a' }, { x: null, z: '없던 값' }, { x: -1e9, z: null }] }, async () => {});
  assert.ok(Math.abs(out[0].pred - 77) < 1e-6); finite(out);
});

test('되돌리기 어려운 가공도 예외 없이 끝난다', () => {
  const ds = toDataset('d', 'x,c,k\n1,5,a1\n,5,b\n3,5,a2\n');
  assert.deepEqual(applyOp(ds, { type: 'kbins', col: 'x', strategy: 'uniform', n_bins: 5 }).data.x_KD2, [0, null, 4]);
  assert.deepEqual(applyOp(ds, { type: 'scale', col: 'c', method: 'standard' }).data.c_SS, [0, 0, 0]);
  assert.deepEqual(applyOp(ds, { type: 'regex', col: 'k', pattern: '\\d' }).data.k_RE, ['1', null, '2']);
  assert.equal(applyOp(ds, { type: 'impute', col: 'x', strategy: 'constant', fill: '글자' }).columns.at(-1).dtype, 'object');
  const none = applyOps(ds, [{ type: 'filter', col: 'x', method: 'iqr', mult: -9 }]);
  for (const o of [{ type: 'impute', col: 'x', strategy: 'mean' }, { type: 'scale', col: 'x', method: 'minmax' }, { type: 'quantile', col: 'x' }, { type: 'quantile', col: 'x', strategy: 'normal' }, { type: 'kbins', col: 'x', strategy: 'kmeans' },
    { type: 'numeric', col: 'x', strategy: 'log' }, { type: 'encode', col: 'k', method: 'onehot' }, { type: 'filter', col: 'x', method: 'percentile' }]) assert.doesNotThrow(() => applyOp(none, o), JSON.stringify(o));
});

test('exam.html의 버전 목록에 모든 모듈이 있고 버전이 하나다', () => {
  const html = readFileSync(new URL('exam.html', root), 'utf8'), map = JSON.parse(html.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1]).imports, files = [];
  const walk = d => { for (const f of readdirSync(new URL(d, root))) { const p = d + f; if (statSync(new URL(p, root)).isDirectory()) walk(p + '/'); else if (p.endsWith('.js')) files.push('./' + p); } };
  walk('assets/js/');
  assert.deepEqual(Object.keys(map).sort(), files.sort());
  assert.equal(new Set(html.match(/\?v=[\w.-]+/g)).size, 1);
  for (const [k, v] of Object.entries(map)) assert.equal(v.split('?')[0], k);
});
