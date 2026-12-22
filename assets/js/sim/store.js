// 시뮬레이터 상태: 작업공간 파일(원본 + 저장된 가공데이터 = ops 목록), 가져온 파일, 저장 모델. localStorage에 보존.
import { toDataset } from '../core/csv.js';
import { applyOp, produced } from '../core/ops.js';

// 가공 내역을 차례로 적용한다. 앞 단계를 다시 적용하면 그 단계가 목록 맨 뒤로 가서, 그 결과 컬럼을 쓰는 단계
// (예: X_IM 인코딩)가 재료보다 먼저 올 수 있다. 그런 단계는 미뤘다가 재료 컬럼이 생기면 바로 이어서 적용하고,
// 끝내 적용할 수 없는 단계는 뺀다. 저장된 내역의 순서가 어긋나 있어도 화면이 항상 열리게 하기 위함이다.
export function applyOps(raw, ops) {
  let ds = raw, wait = [];
  const done = [];
  const makes = (o, col) => (produced(o) || []).some(p => (p.endsWith('*') ? col.startsWith(p.slice(0, -1)) : p === col));
  const run = op => {
    if (!ds.columns.some(c => c.name === op.col)) {
      // 이미 없는 컬럼의 삭제는 할 일이 없다(미뤄 두면 나중에 다시 만든 컬럼까지 지운다)
      if (op.type !== 'drop' || wait.some(o => makes(o, op.col))) wait.push(op);
      return false;
    }
    try { ds = applyOp(ds, op); } catch { wait.push(op); return false; }
    done.push(op);
    return true;
  };
  for (const op of ops) {
    let again = run(op);
    while (again && wait.length) { const w = wait; wait = []; again = w.map(run).includes(true); }
  }
  return { ...ds, ops: done };
}

export function createStore(round, meta, rawText, ns = `aicebasicx.r${round}`, onFail = () => {}) {
  const KEY = `${ns}.sim`;
  const raw = toDataset(meta.file, rawText);
  const rawBytes = new Blob([rawText]).size;
  const fresh = () => ({ files: [{ name: meta.file, ops: [] }], imported: [], importedAt: {}, models: [] });
  let st;
  try { st = JSON.parse(localStorage.getItem(KEY)); } catch { st = null; }
  // 저장된 기록이 일부 망가져 있어도 화면이 열리게, 쓸 수 있는 것만 남긴다
  if (!st || !Array.isArray(st.files)) st = fresh();
  st.files = st.files.filter(f => f && typeof f.name === 'string' && f.name !== meta.file).map(f => ({ name: f.name, ops: Array.isArray(f.ops) ? f.ops.filter(o => o && o.type && o.col !== undefined) : [] }));
  st.files.unshift({ name: meta.file, ops: [] }); // 원본은 언제나 가공 없는 상태로 있다
  if (!Array.isArray(st.imported)) st.imported = [];
  st.models = Array.isArray(st.models) ? st.models.filter(m => m && m.name && m.cfg && Array.isArray(m.cfg.inputs) && (m.kind === 'dl' ? m.result : Array.isArray(m.rows) && m.rows[0])) : [];
  if (!st.importedAt || typeof st.importedAt !== 'object') st.importedAt = {};
  const cache = new Map();
  // 저장 공간이 없거나 막혀 있어도 이번 화면에서는 계속 쓸 수 있게 한다
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch { if (!warned) { warned = true; onFail(); } } };
  let warned = false;
  const listeners = new Set();
  const emit = () => listeners.forEach(f => f());

  function build(ops, name) {
    return { ...applyOps(raw, ops), name };
  }
  const stamp = name => { st.importedAt[name] = Date.now(); };

  return {
    raw, rawBytes,
    files: () => st.files.map(f => f.name),
    sourceFiles: () => [{ name: meta.file, bytes: rawBytes }],
    imported: () => st.imported.filter(n => st.files.some(f => f.name === n)),
    importedAt: n => st.importedAt[n] || Date.now(),
    isImported: n => st.imported.includes(n),
    importFile(name) { if (!st.imported.includes(name)) st.imported.push(name); stamp(name); save(); emit(); },
    dataset(name) {
      if (!cache.has(name)) {
        const f = st.files.find(x => x.name === name);
        if (!f) return null;
        cache.set(name, build(f.ops, name));
      }
      return cache.get(name);
    },
    build,
    saveProcessed(baseName, ops) {
      const name = baseName.replace(/(_processed)?\.csv$/i, '') + '_processed.csv';
      const i = st.files.findIndex(f => f.name === name);
      if (i >= 0) st.files[i].ops = ops; else st.files.push({ name, ops });
      cache.delete(name);
      if (!st.imported.includes(name)) st.imported.push(name);
      stamp(name);
      save(); emit();
      return name;
    },
    models: () => st.models,
    saveModel(m) {
      const i = st.models.findIndex(x => x.name === m.name);
      if (i >= 0) st.models[i] = m; else st.models.push(m);
      save(); emit();
    },
    deleteModel(name) { st.models = st.models.filter(m => m.name !== name); save(); emit(); },
    clear() { st = fresh(); cache.clear(); save(); emit(); },
    on(f) { listeners.add(f); return () => listeners.delete(f); },
    reset() { try { localStorage.removeItem(KEY); } catch { /* 저장소 차단 */ } },
  };
}
