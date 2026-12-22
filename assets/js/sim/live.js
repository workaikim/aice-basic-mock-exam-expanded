// 미리 계산해 둔 결과가 없는 설정도 막지 않고 실제로 학습·예측한다 (core/learn.js를 워커에서 실행).
import { h, toast, errorModal } from './ui.js';
import { mlKey, dlKey } from '../core/keys.js';
import { relevantSig, opToken, opsSignature, produced } from '../core/ops.js';
import { isNull } from '../core/stats.js';

/* ---------- 워커 ---------- */
const url = new URL('../core/learn-worker.js' + new URL(import.meta.url).search, import.meta.url);
let pool = [], seq = 0, broken = false;
function worker(i) {
  if (!pool[i]) {
    const w = new Worker(url, { type: 'module' }), wait = new Map();
    w.onmessage = ({ data }) => { const j = wait.get(data.id); if (!j) return; if ('progress' in data) return j.prog(data.progress); wait.delete(data.id); if (data.error) j.no(Object.assign(new Error(data.error.message), { code: data.error.code })); else j.ok(data.out); };
    w.onerror = e => { e.preventDefault?.(); pool[i] = null; w.terminate(); wait.forEach(j => j.no(Object.assign(new Error('worker'), { code: 'worker' }))); };
    pool[i] = { w, wait };
  }
  return pool[i];
}
function stopAll() { pool.forEach(p => { if (p) { p.w.terminate(); p.wait.forEach(j => j.no(Object.assign(new Error('cancel'), { code: 'cancel' }))); } }); pool = []; }
// 워커를 쓸 수 없는 브라우저: 같은 코드를 화면 스레드에서 조금씩 끊어 돌린다
let stopMain = 0;
async function runHere(job, prog) {
  const { runJob } = await import('../core/learn.js'), at = stopMain; let last = Date.now();
  return runJob(job, async f => { if (at !== stopMain) throw Object.assign(new Error('cancel'), { code: 'cancel' }); if (Date.now() - last > 60) { prog(f); await new Promise(r => setTimeout(r)); last = Date.now(); } });
}
async function run(job, prog, slot = 0) {
  if (!broken && typeof Worker !== 'undefined') {
    try { return await new Promise((ok, no) => { const p = worker(slot), id = ++seq; p.wait.set(id, { ok, no, prog }); p.w.postMessage({ id, job }); }); } catch (e) { if (e.code && e.code !== 'worker') throw e; broken = true; }
  }
  return runHere(job, prog);
}

/* ---------- 진행 창 ---------- */
export function progressBox(text) {
  const bar = h('i', { style: { display: 'block', height: '100%', width: '0%', background: 'var(--a-blue)', transition: 'width .2s' } });
  const cancel = h('button', { type: 'button', class: 'abtn line sm' }, '취소');
  const back = h('div', { class: 'a-modal-back light' }, h('div', { class: 'a-spin-box' }, h('div', { class: 'a-spin' }), h('div', {}, text),
    h('div', { style: { width: '210px', height: '5px', borderRadius: '3px', overflow: 'hidden', background: 'rgba(125,140,160,.25)' } }, bar), cancel));
  document.body.append(back);
  return { close: () => back.remove(), set: f => { bar.style.width = `${Math.round(Math.min(1, Math.max(0, f)) * 100)}%`; }, onCancel: f => { cancel.onclick = f; } };
}
// 미리 계산한 설정과 직접 학습하는 설정이 같은 모습으로 보이게 한다(기다리는 창만 보고 정답 설정인지 알 수 없게)
export function pretend(text, ms) {
  const box = progressBox(text), t0 = Date.now();
  return new Promise(ok => {
    const end = v => { clearInterval(t); box.close(); ok(v); }, t = setInterval(() => { const f = (Date.now() - t0) / ms; box.set(f); if (f >= 1) end(true); }, 100);
    box.onCancel(() => { toast('학습을 취소했습니다'); end(false); });
  });
}
// 학습·예측 실행. 취소하거나 할 수 없는 설정이면 null (화면과 이전 결과는 그대로 둔다)
export async function work(text, job) {
  const box = progressBox(text);
  box.onCancel(() => { stopMain++; stopAll(); });
  try {
    if (job.op === 'ml' && job.spec.models.length > 1 && !broken) { // 모델마다 따로 계산해도 결과가 같으므로 여유 있는 PC에서는 나누어 돌린다
      const ids = job.spec.models, n = Math.min(ids.length, 3, Math.max(1, (navigator.hardwareConcurrency || 2) - 1)), w = { lr: 1, knn: 2, dt: 1, rf: 8, lightgbm: 6 }, parts = Array.from({ length: n }, () => ({ ids: [], w: 0, f: 0 }));
      for (const id of ids.slice().sort((a, b) => w[b] - w[a])) { const p = parts.reduce((a, b) => (b.w < a.w ? b : a)); p.ids.push(id); p.w += w[id]; }
      const tot = parts.reduce((a, p) => a + p.w, 0);
      const out = await Promise.all(parts.map((p, i) => run({ op: 'ml', spec: { ...job.spec, models: p.ids } }, f => { p.f = f; box.set(parts.reduce((a, q) => a + q.f * q.w, 0) / tot); }, i)));
      return { type: out[0].type, rows: ids.map(id => out.flatMap(o => o.rows).find(r => r.index === id)) };
    }
    return await run(job, f => box.set(f));
  } catch (e) {
    if (e.code === 'cancel') toast('학습을 취소했습니다');
    else if (e.code === 'type' || e.code === 'rows') errorModal(e.message, '알림');
    else { console.warn(e); errorModal('계산을 마치지 못했습니다. 설정은 그대로 있으니 버튼을 다시 눌러 주세요.', '알림'); }
    return null;
  } finally { box.close(); }
}

/* ---------- 미리 계산한 결과를 써도 되는지 ---------- */
// 학습 키(relevantSig)는 바로 앞 가공만 본다. 앞의 앞 단계(예: 최빈값 대신 다른 값으로 채운 뒤 인코딩)나 직접 입력한 fill_value가
// 다르면 키가 같아도 데이터가 다르므로, 거슬러 올라간 가공 내역이나 실제 값이 같을 때만 미리 계산한 결과를 쓴다.
function lineage(ops, cols) {
  const set = new Set(cols), toks = new Set(); let more = true;
  while (more) {
    more = false;
    for (const o of ops) {
      const p = produced(o), t = opToken(o) + (o.type === 'impute' && o.strategy === 'constant' ? `=${o.fill}` : '');
      if (o.type === 'drop' || toks.has(t) || !(p === null || p.some(x => (x.endsWith('*') ? [...set].some(c => c.startsWith(x.slice(0, -1))) : set.has(x))))) continue;
      toks.add(t); set.add(o.col); more = true;
    }
  }
  return [...toks].sort().join('|');
}
function sameData(A, B, cols) {
  if (A.rows !== B.rows) return false;
  return cols.every(c => { const a = A.data[c], b = B.data[c]; if (!a || !b) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i] && !(isNull(a[i]) && isNull(b[i]))) return false; return true; });
}
export function trustedSig(ctx, D, cols) {
  const ops = ctx.train && ctx.train.process_ops, sig = relevantSig(D.ops || [], cols);
  if (!Array.isArray(ops)) return sig;
  ctx.ref ||= ctx.store.build(ops, 'ref');
  if (sameData(D, ctx.ref, cols)) return relevantSig(ops, cols);
  return lineage(D.ops || [], cols) === lineage(ops, cols) ? sig : null;
}

/* ---------- 학습 설정 → 작업 ---------- */
const dtypeOf = (D, n) => D.columns.find(c => c.name === n).dtype;
export function mlSpec(D, cfg, models, params, cvOn = true) {
  return { kind: 'ml', key: JSON.stringify([opsSignature(D.ops || []), mlKey(cfg), params]), dtype: cfg.dtype, ratio: cfg.ratio, cv: cfg.cv, folds: cfg.folds, imbalance: cfg.imbalance, outlier: cfg.outlier, outlierPct: cfg.outlierPct,
    models, params, cvOn, y: { name: cfg.out, values: D.data[cfg.out] }, cols: cfg.inputs.map(n => ({ name: n, cat: dtypeOf(D, n) === 'object', values: D.data[n] })) };
}
// extra: 미리 계산한 결과에 없는 세부 설정 { folds, cols: { 이름: { type, emb, drop } } }
export function dlSpec(ctx, D, cfg, extra = {}, maxEpochs) {
  const ref = (ctx.train && ctx.train.dl) || {}, act = cfg.outCfg.activation, same = act === ((ref.outCfg || {}).activation);
  const X = extra.cols || {};
  return { kind: 'dl', key: JSON.stringify([opsSignature(D.ops || []), dlKey(cfg), extra]), outType: cfg.outType, outCfg: cfg.outCfg, epochs: cfg.epochs, maxEpochs, batch: cfg.batch, earlyStop: cfg.earlyStop, optimizer: cfg.optimizer, lr: cfg.lr, folds: extra.folds || 1,
    // 문항의 활성함수는 미리 계산할 때처럼 relu 신경망으로, tanh·sigmoid로 바꾸면 그 함수로 학습한다
    hiddenAct: !same && (act === 'tanh' || act === 'sigmoid') ? act : 'relu', legacy: !ref.net, znorm: !!ref.znorm,
    y: { name: cfg.out, values: D.data[cfg.out] },
    cols: cfg.inputs.map(n => ({ name: n, values: D.data[n], cat: X[n] ? X[n].type === 'Category' : dtypeOf(D, n) === 'object', drop: X[n] ? X[n].drop : 0 })) };
}
// 실제 AIDU라면 오래 걸리거나 오류가 날 수 있는 조건: 결과와 함께 보여 줄 안내 (어느 컬럼인지는 알려 주지 않는다)
export function notesFor(spec, capped) {
  const out = [], cls = spec.dtype === 'Categorical' || spec.outType === 'Category';
  const kinds = v => { const s = new Set(); for (const x of v) { if (!isNull(x)) s.add(x); } return s.size; };
  if (spec.cols.some(c => c.values.some(isNull))) out.push('입력 컬럼에 결측치가 있어 평균값(문자는 최빈값)으로 채워 학습했습니다. 실제 AIDU에서는 결측치가 있으면 학습이 끝나지 않을 수 있습니다.');
  if (spec.y.values.some(isNull)) out.push('Output 컬럼이 비어 있는 행은 빼고 학습했습니다. 실제 AIDU에서는 오류가 날 수 있습니다.');
  if (spec.cols.some(c => c.cat && kinds(c.values) > 40)) out.push('입력 컬럼 중에 값의 종류가 아주 많은 컬럼이 있습니다. 실제 AIDU에서는 학습이 매우 오래 걸릴 수 있습니다.');
  if (cls && kinds(spec.y.values) > 12) out.push('Output 컬럼의 값 종류가 많아 자주 나온 값만 분류하도록 학습했습니다. 실제 AIDU에서는 오류가 나거나 매우 오래 걸릴 수 있습니다.');
  if (capped) out.push('계산할 양이 많아 중간까지 학습한 결과입니다. 실제 AIDU에서는 학습이 매우 오래 걸릴 수 있습니다.');
  return out;
}
export const noteBox = notes => (notes && notes.length ? h('div', { class: 'live-note', style: { margin: '0 0 10px', fontSize: '13px', lineHeight: '1.55', color: 'var(--a-sub)' } }, notes.map(t => h('div', {}, `※ ${t}`))) : null);
export const predictJob = (spec, rows, model, anchors) => ({ op: 'predict', spec, rows, model, anchors });
