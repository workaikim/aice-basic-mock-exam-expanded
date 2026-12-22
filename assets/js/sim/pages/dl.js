import { h, pageHeader, settingsCard, resultCard, label, slider, btn, dropdown, emptyState, chartCard, toast } from '../ui.js';
import { dlKey } from '../../core/keys.js';
import { relevantSig } from '../../core/ops.js';
import { trustedSig, dlSpec, notesFor, noteBox, work, pretend } from '../live.js';
import { hasMissing } from './mlcfg.js';
import { names, curName, dataDropdown, noDataText, ioLists, inputsOf, unsavedGuard, saveModelDialog } from './common.js';

const g6 = v => String(Number(Number(v).toPrecision(6)));
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const LINE = { train: '#1f77b4', validation: '#ff7f0e', test: '#2ca02c' };

// AIDU(ludwig) 학습 로그 형태로 표시
export function dlLog(result, out, rows, batch) {
  const C = result.curves, mets = Object.keys(C);
  const n = C.loss.train.length;
  const trainN = Math.round(rows * 0.7), valN = Math.round(rows * 0.1), testN = rows - trainN - valN;
  const st = k => Math.max(1, Math.ceil(k / batch));
  const bar = (label, k, e, j) => `${label}: 100%|##########| ${st(k)}/${st(k)} [00:00<00:00, ${(620 + ((e * 131 + j * 47) % 380) + ((e * 7 + j) % 100) / 100).toFixed(2)}it/s]`;
  const tbl = (head, rowsArr) => h('div', { class: 'lg-tw' }, h('table', { class: 'lg-t' }, h('thead', {}, h('tr', {}, head.map(x => h('th', {}, x)))), h('tbody', {}, rowsArr.map(r => h('tr', {}, r.map(x => h('td', {}, x)))))));
  const kids = [];
  let best = Infinity, bestE = 1, lastImp = 0;
  const HEAD = 60, skip = n > HEAD * 2 + 20; // Epoch가 아주 많으면 앞뒤 60개씩만 그린다(화면이 멈추지 않게)
  for (let e = 0; e < n; e++) {
    if (skip && e >= HEAD && e < n - HEAD) {
      const q = C.loss.validation[e]; if (q < best) { best = q; bestE = e + 1; lastImp = e; }
      if (e === HEAD) kids.push(h('p', { class: 'lg-p' }, `... Epoch ${HEAD + 1} ~ ${n - HEAD} 로그 생략 ...`));
      continue;
    }
    kids.push(h('p', { class: 'lg-p' }, `Epoch ${e + 1}`, h('br'), bar('Training', trainN, e, 0), h('br'), bar('Evaluation train', trainN, e, 1), h('br'),
      bar('Evaluation validation', valN, e, 2), h('br'), bar('Evaluation test', testN, e, 3), h('br'), `Took ${(0.07 + ((e * 37) % 30) / 1000).toFixed(4)}s`));
    kids.push(tbl([out, ...mets], ['train', 'validation', 'test'].map(p => [p, ...mets.map(m => g6(C[m][p][e]))])));
    kids.push(tbl(['combined', 'loss'], ['train', 'validation', 'test'].map(p => [p, g6(C.loss[p][e])])));
    const v = C.loss.validation[e];
    if (v < best) { best = v; bestE = e + 1; lastImp = e; kids.push(h('p', { class: 'lg-p' }, 'Validation loss on combined improved')); }
    else kids.push(h('p', { class: 'lg-p' }, `Last improvement of combined validation loss happened ${e - lastImp} epoch${e - lastImp > 1 ? 's' : ''} ago`));
  }
  if (result.capped) kids.push(h('p', { class: 'lg-p' }, 'Training stopped: time budget reached.'));
  else if (n < (result.epochsSet || n)) kids.push(h('p', { class: 'lg-p' }, 'EARLY STOPPING due to lack of validation improvement.'));
  kids.push(h('p', { class: 'lg-p' }, `Best validation model epoch: ${bestE}`, h('br'), `Best validation model loss on validation set combined: ${C.loss.validation[bestE - 1]}`, h('br'),
    `Best validation model loss on test set combined: ${C.loss.test[bestE - 1]}`));
  kids.push(h('div', { class: 'lg-hr' }), h('span', { class: 'lg-pill' }, 'evaluation'), h('pre', { class: 'lg-pre' }, result.text));
  return h('div', { class: 'dl-log' }, kids);
}

export function render(el, ctx) {
  const list = names(ctx);
  const st = { name: curName(ctx, list), out: null, excl: [], hi: null, col: {}, oc: null, epochs: 10, batch: 128, earlyStop: 5, optimizer: 'adam', lr: 0.001, folds: 1 };
  let result = null, view = 'log', tab = 0, saved = true, lastCfg = null, rowsN = 0, busy = false;
  const rc = resultCard('딥러닝 학습 결과');
  const c1 = h('div'), c2 = h('div'), c3 = h('div', { class: 'dl-par' });
  const ds = () => ctx.store.dataset(st.name);
  ctx.state.leaveGuard = () => (saved ? true : unsavedGuard());
  const dtypeOf = n => ds().columns.find(c => c.name === n).dtype;
  const defCol = n => { const cat = dtypeOf(n) === 'object'; return { type: cat ? 'Category' : 'Numerical', enc: cat ? 'dense' : 'passthrough', emb: 50, drop: 0 }; };
  const colCfg = n => st.col[n] || (st.col[n] = defCol(n));
  const setOut = n => { const cat = dtypeOf(n) === 'object'; st.oc = { type: cat ? 'Category' : 'Numerical', activation: cat ? 'softmax' : 'linear', fcLayers: 0, fcSize: 256, dropout: 0 }; };

  function drawMid() {
    const hi = st.hi;
    if (!hi || hi.list === 'ex' || (hi.list === 'out' && !st.out)) { c2.replaceChildren(h('div', { class: 'pc-ph' }, 'Input/Output 컬럼을 선택하여 레이어 설정을 해주세요.')); return; }
    if (hi.list === 'out') {
      const o = st.oc;
      c2.replaceChildren(label('데이터 유형'), dropdown(['Numerical', 'Category'], o.type, v => { o.type = v; o.activation = v === 'Category' ? 'softmax' : 'linear'; drawMid(); }),
        h('div', { class: 'hr' }), label('디코더 선택'), dropdown([o.type === 'Category' ? 'classifier' : 'regressor'], o.type === 'Category' ? 'classifier' : 'regressor', null),
        h('div', { class: 'hr' }), label('활성함수'), dropdown(['linear', 'relu', 'sigmoid', 'tanh', 'softmax'], o.activation, v => { o.activation = v; }),
        h('div', { class: 'hr' }), label('FC 레이어 수'), slider({ min: 0, max: 10, value: o.fcLayers, onChange: v => { o.fcLayers = v; } }),
        h('div', { class: 'hr' }), label('FC 레이어 크기'), slider({ min: 1, max: 1024, value: o.fcSize, onChange: v => { o.fcSize = v; } }),
        h('div', { class: 'hr' }), label('드롭아웃'), slider({ min: 0, max: 0.99, step: 0.01, decimals: 2, value: o.dropout, onChange: v => { o.dropout = v; } }));
      return;
    }
    const c = colCfg(hi.name);
    const k = [label('데이터 유형'), dropdown(['Numerical', 'Category'], c.type, v => { c.type = v; c.enc = v === 'Category' ? 'dense' : 'passthrough'; drawMid(); }),
      h('div', { class: 'hr' }), label('인코더 선택'), dropdown(c.type === 'Category' ? ['dense', 'sparse'] : ['passthrough', 'dense'], c.enc, v => { c.enc = v; })];
    if (c.type === 'Category') k.push(h('div', { class: 'hr' }), label('임베딩 크기'), slider({ min: 0, max: 1024, value: c.emb, onChange: v => { c.emb = v; } }),
      h('div', { class: 'hr' }), label('드롭아웃'), slider({ min: 0, max: 0.99, step: 0.01, decimals: 2, value: c.drop, onChange: v => { c.drop = v; } }));
    c2.replaceChildren(...k);
  }
  function draw() {
    const D = st.name ? ds() : null;
    c1.replaceChildren(label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; st.out = null; st.excl = []; st.hi = null; st.col = {}; draw(); }),
      ...(D ? ioLists(D, st, draw, setOut) : []));
    drawMid();
    c3.replaceChildren(h('div', { class: 'sec-l sm' }, '학습 파라미터 설정'), h('div', { class: 'dl-par-s' },
      label('Epochs'), slider({ min: 1, max: 1024, value: st.epochs, onChange: v => { st.epochs = v; } }), h('div', { class: 'hr' }),
      label('Batch Size'), slider({ min: 1, max: 1024, value: st.batch, onChange: v => { st.batch = v; } }), h('div', { class: 'hr' }),
      label('Early Stop'), slider({ min: 1, max: 1000, value: st.earlyStop, onChange: v => { st.earlyStop = v; } }), h('div', { class: 'hr' }),
      label('Optimizer'), dropdown(['adam', 'adamw', 'sgd', 'rmsprop', 'adagrad', 'adadelta'], st.optimizer, v => { st.optimizer = v; }), h('div', { class: 'hr' }),
      label('Learning Rate'), slider({ min: 0.001, max: 1, step: 0.001, decimals: 3, value: st.lr, onChange: v => { st.lr = v; } }), h('div', { class: 'hr' }),
      label('교차 검증 fold 수'), slider({ min: 1, max: 10, value: st.folds, onChange: v => { st.folds = v; } })),
    h('div', { class: 'go' }, btn('학습 시작', train, { disabled: !(D && st.out && inputsOf(D, st).length) })));
  }
  async function train() {
    if (busy) return; busy = true;
    try { await learn(); } finally { busy = false; }
  }
  async function learn() {
    const D = ds(), inputs = inputsOf(D, st), encoders = {}, extra = {};
    if (st.folds !== 1) extra.folds = st.folds;
    for (const n of inputs) {
      const c = colCfg(n), d = defCol(n);
      if (c.type !== d.type || (c.type === 'Category' && (c.emb !== 50 || c.drop !== 0))) (extra.cols ||= {})[n] = { type: c.type, emb: c.emb, drop: c.type === 'Category' ? c.drop : 0 };
      encoders[n] = c.enc;
    }
    const cfg = { sig: relevantSig(D.ops || [], [...inputs, st.out]), out: st.out, outType: st.oc.type, inputs,
      outCfg: { activation: st.oc.activation, fcLayers: st.oc.fcLayers, fcSize: st.oc.fcSize, dropout: st.oc.dropout },
      encoders, epochs: st.epochs, batch: st.batch, earlyStop: st.earlyStop, optimizer: st.optimizer, lr: st.lr };
    const sig = trustedSig(ctx, D, [...inputs, st.out]);
    let r = (sig !== null && !Object.keys(extra).length && !hasMissing(D, [...inputs, st.out]) && ctx.dl[dlKey({ ...cfg, sig })]) || null, notes = [];
    const text = '딥러닝 모델을 학습하고 있습니다...', live = !r;
    if (r) { if (!(await pretend(text, 2500 + Math.random() * 1200))) return; } else {
      const spec = dlSpec(ctx, D, cfg, extra);
      r = await work(text, { op: 'dl', spec });
      if (!r) return;
      notes = notesFor(spec, r.capped);
    }
    result = { ...r, epochsSet: cfg.epochs, notes, live, extra, ops: D.ops || [] }; saved = false; view = 'log'; tab = 0; rowsN = D.rows;
    lastCfg = { ...cfg, dataset: st.name };
    toast('DL 모델 학습이 완료되었습니다', 'ok');
    drawResult();
  }
  function drawResult() {
    rc.actions(btn(view === 'log' ? '차트 보기' : '결과 보기', () => { view = view === 'log' ? 'chart' : 'log'; drawResult(); }, { size: 'sm' }), btn('모델 저장', saveModel, { size: 'sm' }));
    if (view === 'log') { rc.body.replaceChildren(noteBox(result.notes), dlLog(result, lastCfg.out, rowsN, lastCfg.batch)); return; }
    const C = result.curves;
    const titles = [`${cap(lastCfg.out)} Learning Curve`, 'Combined Learning Curve'];
    const mets = tab === 0 ? Object.keys(C) : ['loss'];
    const cc = chartCard(titles[tab], { height: 420 });
    const traces = [], layout = { legend: { orientation: 'v' }, margin: { l: 50, r: 20, t: 30, b: 50 }, annotations: [] };
    mets.forEach((m, i) => {
      const ax = i ? String(i + 1) : '';
      const w = 1 / mets.length;
      layout['xaxis' + ax] = { domain: [i * w + (i ? 0.04 : 0), (i + 1) * w - 0.02], title: { text: 'Epoch' }, anchor: 'y' + ax };
      layout['yaxis' + ax] = { anchor: 'x' + ax };
      layout.annotations.push({ text: m, x: i * w + w / 2, y: 1.04, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 11 } });
      for (const p of ['train', 'validation', 'test']) traces.push({ type: 'scatter', mode: 'lines+markers', name: p, legendgroup: p, showlegend: i === 0, x: C[m][p].map((_, j) => j + 1), y: C[m][p], xaxis: 'x' + ax, yaxis: 'y' + ax, line: { color: LINE[p] }, marker: { size: 5, color: LINE[p] } });
    });
    cc.draw(traces, layout);
    rc.body.replaceChildren(noteBox(result.notes), h('div', { class: 'tabs' }, titles.map((t, i) => h('button', { type: 'button', class: 'tab' + (i === tab ? ' on' : ''), onclick: () => { tab = i; drawResult(); } }, t))), cc.el);
  }
  function saveModel() {
    const base = lastCfg.dataset.replace(/\.csv$/i, '');
    const n = ctx.store.models().filter(m => m.name.startsWith(`${base}_dl_`)).length + 1;
    saveModelDialog(ctx, `${base}_dl_${n}`, name => {
      ctx.store.saveModel({ kind: 'dl', name, type: result.type, cfg: lastCfg, ops: result.ops, live: result.live, extra: result.extra, epochsRun: result.epochs_run, result: { metrics: result.metrics, text: result.text, importance: result.importance, sims: result.sims || [] } });
      saved = true; toast('모델이 저장되었습니다', 'ok');
    });
  }
  rc.body.append(emptyState(list.length ? '학습 시작 버튼을 클릭하여 딥러닝 학습을 시작하세요' : noDataText()));
  draw();
  el.append(h('div', { class: 'pg' }, pageHeader('brain', '딥러닝 학습', '딥러닝 모델을 구성하고 선택한 데이터로 학습을 수행합니다'),
    h('div', { class: 'pg-body stk-l' }, settingsCard('학습 설정', [c1, c2, c3], { width: 752 }), rc.el)));
}
