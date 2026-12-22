import { h, pageHeader, settingsCard, resultCard, label, colList, slider, btn, dropdown, emptyState, chartCard, toast, help, COLORS } from '../ui.js';
import { mlKey } from '../../core/keys.js';
import { mlDefaults, buildMlCfg, sortRows, hasMissing, CLS_METRICS, REG_METRICS, ML_PARAMS, paramDefaults, isDefaultParams } from './mlcfg.js';
import { trustedSig, mlSpec, notesFor, noteBox, work, pretend } from '../live.js';
import { names, curName, dataDropdown, noDataText, ioLists, inputsOf, unsavedGuard, saveModelDialog } from './common.js';

export const ML_MODELS = {
  Categorical: [['lr', 'Logistic Regression'], ['knn', 'K Nearest Neighbor'], ['dt', 'Decision Tree'], ['rf', 'Random Forest'], ['lightgbm', 'Light Gradient Boosting Machine']],
  Numeric: [['lr', 'Linear Regression'], ['knn', 'K Neighbors Regressor'], ['dt', 'Decision Tree Regressor'], ['rf', 'Random Forest Regressor'], ['lightgbm', 'Light Gradient Boosting Machine']],
};
export function comparisonChart(title, rows, metrics, height = 600) {
  const cc = chartCard(title, { height });
  // AIDU 범례는 긴 모델 이름을 앞 7글자 + '...'로 줄여 보여준다 (마우스를 올리면 전체 이름)
  const short = n => (n.length > 10 ? n.slice(0, 7) + '...' : n);
  cc.draw(rows.map((r, i) => ({ type: 'bar', name: short(r.model), x: metrics, y: metrics.map(m => r.metrics[m]), marker: { color: COLORS[i % COLORS.length] },
    hovertemplate: `${r.model}<br>%{x}: %{y:.4f}<extra></extra>` })),
    { barmode: 'group', xaxis: { title: { text: 'Metrics' } }, yaxis: { title: { text: 'Score' } }, legend: { title: { text: 'Model' } }, margin: { l: 55, r: 20, t: 20, b: 50 } });
  return cc.el;
}

// 분류 모델 1개의 검증(hold-out) 평가 차트: AIDU는 머신러닝 학습 [차트 보기]와 AI 모델 활용 [모델 학습 결과]에서 탭으로 보여준다
export const TRAIN_TABS = [['roc', 'ROC Curve'], ['pr', 'Precision-Recall Curve'], ['cm', 'Confusion Matrix'], ['rep', 'Classification Report']];
export const USE_TABS = [['rep', 'Classification Report'], ['cm', 'Confusion Matrix'], ['pr', 'Precision Recall'], ['roc', 'AUC(ROC Curve)']];
export function evalTabs(hold, tabs) {
  let cur = tabs[0][0];
  const bar = h('div', { class: 'ev-tabs' }), box = h('div');
  const show = () => {
    bar.replaceChildren(...tabs.map(([k, t]) => h('button', { type: 'button', class: 'ev-tab' + (k === cur ? ' on' : ''), onclick: () => { cur = k; show(); } }, t)));
    box.replaceChildren(evalChart(hold, cur));
  };
  show();
  return h('div', { class: 'ev-wrap' }, bar, box);
}
function evalChart(hold, k) {
  const L = hold.labels, noGrid = { gridcolor: 'rgba(0,0,0,0)', showline: false, zeroline: false, type: 'category' };
  if (k === 'cm' || k === 'rep') {
    const M = ['precision', 'recall', 'f1-score'];
    const z = k === 'cm' ? hold.cm : L.map(c => M.map(m => hold.report[c][m]));
    const cc = chartCard(k === 'cm' ? 'Confusion Matrix' : 'Classification Report', { height: 520 });
    cc.draw([{ type: 'heatmap', z, x: k === 'cm' ? L : M, y: L, colorscale: 'Viridis', xgap: 0, ygap: 0,
      text: z.map(r => r.map(v => (k === 'cm' ? String(v) : String(Number(v.toFixed(4)))))), texttemplate: '%{text}', textfont: { size: 13, shadow: 'none' },
      hovertemplate: (k === 'cm' ? '실제 %{y}<br>예측 %{x}' : 'class %{y}<br>%{x}') + '<br>%{z}<extra></extra>' }],
    { margin: { l: 40, r: 20, t: 40, b: 20 }, xaxis: { ...noGrid, side: 'top' }, yaxis: { ...noGrid, autorange: 'reversed' } });
    return cc.el;
  }
  const roc = k === 'roc', src = roc ? hold.roc : hold.pr;
  const cc = chartCard(roc ? 'ROC Curve' : 'Precision-Recall Curve', { height: 520 });
  const tr = Object.entries(src).map(([c, d], i) => ({ type: 'scatter', mode: 'lines', x: roc ? d.fpr : d.recall, y: roc ? d.tpr : d.precision,
    name: roc ? `ROC of class ${c}, AUC = ${d.auc.toFixed(2)}` : `Precision-Recall of class ${c}, AP = ${d.ap.toFixed(2)}`, line: { color: COLORS[i % COLORS.length] } }));
  if (roc) tr.push({ type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], line: { dash: 'dash', color: '#9aa0a6' }, showlegend: false, hoverinfo: 'skip' });
  cc.draw(tr, { xaxis: { title: { text: roc ? 'False Positive Rate' : 'Recall' }, range: [0, 1] }, yaxis: { title: { text: roc ? 'True Positive Rate' : 'Precision' }, range: [0, 1.05] },
    legend: { x: 0.98, xanchor: 'right', y: 0.02, yanchor: 'bottom' }, margin: { l: 60, r: 20, t: 20, b: 50 } });
  return cc.el;
}

export function render(el, ctx) {
  const list = names(ctx);
  const st = { name: curName(ctx, list), out: null, excl: [], hi: null, dtype: null, outlier: '포함', outlierPct: 0.01, ratio: 0.7, cv: 'stratifiedkfold', folds: 10, imbalance: '없음', models: [], sort: 'Accuracy', cvOn: 'true', params: {} };
  let shown = null, view = 'table', saved = true, lastCfg = null, busy = false;
  const rc = resultCard('머신러닝 학습 결과');
  const c1 = h('div'), c2 = h('div'), c3 = h('div');
  const ds = () => ctx.store.dataset(st.name);
  ctx.state.leaveGuard = () => (saved ? true : unsavedGuard());

  const setOut = col => { const d = mlDefaults(ds().columns.find(c => c.name === col).dtype); st.dtype = d.dtype; st.cv = d.cv; st.sort = d.sort; st.models = []; if (d.dtype === 'Numeric') st.imbalance = '없음'; };
  function draw() {
    const D = st.name ? ds() : null;
    const dt = st.dtype || 'Categorical';
    c1.replaceChildren(label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; st.out = null; st.excl = []; st.hi = null; st.dtype = null; draw(); }),
      ...(D ? ioLists(D, st, draw, setOut) : []));
    c2.replaceChildren(
      label('데이터 유형 선택'), dropdown(['Numeric', 'Categorical'], st.dtype, v => { st.dtype = v; st.cv = v === 'Numeric' ? 'kfold' : 'stratifiedkfold'; st.sort = v === 'Numeric' ? 'R2' : 'Accuracy'; st.models = []; if (v === 'Numeric') st.imbalance = '없음'; draw(); }, { placeholder: '데이터 유형을 선택하세요', disabled: !st.out }),
      h('div', { class: 'hr' }), label('이상치 제외 여부', help('여러 입력 열의 패턴을 함께 분석하여 이상치로 판단된 행을 학습 데이터에서 제외합니다.\n데이터 가공의 IQR Filter와 달리, 특정 열 기준으로 값을 제거하지 않습니다.')), dropdown(['포함', '제외'], st.outlier, v => { st.outlier = v; draw(); }),
      st.outlier === '제외' ? [label('이상치 제외 범위'), slider({ min: 0.01, max: 0.5, step: 0.01, decimals: 2, value: st.outlierPct, minLabel: '1%', maxLabel: '50%', onChange: v => { st.outlierPct = v; } })] : null,
      h('div', { class: 'hr' }), label('학습 데이터 비율'), slider({ min: 0.1, max: 0.95, step: 0.05, decimals: 2, value: st.ratio, minLabel: '10%', maxLabel: '95%', onChange: v => { st.ratio = v; } }),
      h('div', { class: 'hr' }), label('교차 검증 유형'), dropdown(dt === 'Categorical' ? ['stratifiedkfold', 'kfold'] : ['kfold'], st.cv, v => { st.cv = v; }),
      h('div', { class: 'hr' }), label('교차 검증 fold 수'), slider({ min: 2, max: 10, value: st.folds, onChange: v => { st.folds = v; } }),
      h('div', { class: 'hr' }), label('타겟 데이터 불균형 처리'), dropdown(['없음', 'RandomUnderSampler', 'RandomOverSampler', 'SMOTE'], st.imbalance, v => { st.imbalance = v; }, { disabled: dt !== 'Categorical' }));
    const models = ML_MODELS[dt];
    const k3 = [label('모델 유형'), h('div', { class: 'ro-box' }, dt === 'Categorical' ? 'Classification' : 'Regression'),
      h('div', { class: 'hr' }), label('ML 모델 선택'),
      colList({ items: models.map(([id, l]) => ({ name: id, label: l })), mode: 'pick', selected: st.models, onChange: v => { st.models = models.map(m => m[0]).filter(id => v.includes(id)); draw(); }, footRight: '최대 5' })];
    if (st.models.length === 1) {
      // 모델 1개: 그 모델 전용 파라미터 (AIDU)
      const id = st.models[0], cur = st.params[id] || (st.params[id] = paramDefaults(dt, id));
      k3.push(h('div', { class: 'hr' }), label('모델 Parameter 설정'),
        ...ML_PARAMS[dt][id].flatMap(d => [h('div', { class: 'sub-l sm' }, d.k),
          d.t === 'dd' ? dropdown(d.opts, String(cur[d.k]), v => { cur[d.k] = v; })
            : slider({ min: d.min, max: d.max, step: d.step || 1, decimals: d.dec || 0, value: cur[d.k], onChange: v => { cur[d.k] = v; } })]));
    } else if (st.models.length) {
      k3.push(h('div', { class: 'hr' }), label('모델 Parameter 설정'), h('div', { class: 'sub-l sm' }, 'sort'),
        dropdown(dt === 'Categorical' ? CLS_METRICS : REG_METRICS, st.sort, v => { st.sort = v; if (shown) drawResult(); }),
        h('div', { class: 'sub-l sm' }, 'cross_validation'), dropdown(['true', 'false'], st.cvOn, v => { st.cvOn = v; }));
    }
    k3.push(h('div', { class: 'go' }, btn('학습 시작', train, { disabled: !(D && st.out && st.dtype && st.models.length) })));
    c3.replaceChildren(...k3);
  }
  async function train() {
    if (busy) return; busy = true;
    try { await learn(); } finally { busy = false; }
  }
  async function learn() {
    const D = ds();
    const inputs = inputsOf(D, st);
    if (!inputs.length) return toast('Input 컬럼이 하나도 없습니다. 제외 컬럼에서 Input 컬럼으로 옮겨 주세요.');
    const models = [...st.models], single = models.length === 1, dtype = st.dtype;
    const f = { out: st.out, inputs, dtype, ratioPct: Math.round(st.ratio * 100), cv: st.cv, folds: st.folds, outlier: st.outlier, outlierPct: st.outlierPct, imbalance: st.imbalance };
    const cfg = buildMlCfg(D, f), cvOn = single || st.cvOn === 'true';
    const params = Object.fromEntries(models.map(id => [id, { ...paramDefaults(dtype, id), ...(single ? st.params[id] : null) }]));
    // 미리 계산한 결과: 데이터·설정이 모두 같을 때만. 이웃 수를 바꾼 결과(knn.json)도 나머지 설정이 같을 때만 쓴다
    const sig = trustedSig(ctx, D, [...inputs, st.out]), key = sig === null ? null : mlKey({ ...cfg, sig });
    const kp = params.knn, kt = single && kp && ctx.knn && ctx.knn[kp.n_neighbors];
    let r = null, notes = [];
    if (key && cvOn && !hasMissing(D, [...inputs, st.out])) {
      if (kt && kt.key === key && kp.weights === 'uniform') r = kt;
      else if (!single || isDefaultParams(dtype, models[0], params[models[0]])) r = ctx.ml[key] || null;
      if (r && !models.every(id => r.rows.some(x => x.index === id))) r = null;
    }
    const text = '머신러닝 모델을 학습하고 있습니다...', live = !r;
    if (r) { if (!(await pretend(text, 1800 + Math.random() * 1000))) return; } else {
      const spec = mlSpec(D, cfg, models, params, cvOn);
      r = await work(text, { op: 'ml', spec });
      if (!r) return;
      notes = notesFor(spec);
    }
    saved = false; view = 'table';
    shown = { rows: r.rows.filter(x => models.includes(x.index)), type: r.type, single, dtype, live, notes, ops: D.ops || [], params: single ? params[models[0]] : null };
    lastCfg = { ...cfg, dataset: st.name };
    toast('ML 모델 학습이 완료되었습니다', 'ok');
    drawResult();
  }
  function drawResult() {
    const metrics = shown.type === 'classification' ? CLS_METRICS : REG_METRICS;
    const rows = sortRows(shown.rows, st.sort);
    rc.actions(btn(view === 'table' ? '차트 보기' : '결과 보기', () => { view = view === 'table' ? 'chart' : 'table'; drawResult(); }, { size: 'sm' }), btn('모델 저장', saveModel, { size: 'sm' }));
    if (shown.single) {
      // 모델 1개: AIDU는 Fold별 성능 표(Mean/Std)를, [차트 보기]에서는 분류 평가 차트 탭을 보여준다
      const r0 = rows[0];
      if (view === 'chart') { rc.body.replaceChildren(noteBox(shown.notes), shown.type === 'classification' && r0.holdout ? evalTabs(r0.holdout, TRAIN_TABS) : comparisonChart('Model Comparison', rows, metrics)); return; }
      const line = (k, o) => h('tr', {}, h('td', {}, k), metrics.map(m => h('td', {}, o[m].toFixed(4))));
      rc.body.replaceChildren(noteBox(shown.notes), h('div', { class: 'grid-tbl' }, h('table', { class: 'atbl big res' },
        h('thead', {}, h('tr', {}, ['Fold', ...metrics].map(x => h('th', {}, x)))),
        h('tbody', {}, (r0.folds || []).map((f, i) => line(i.toFixed(4), f)), line('Mean', r0.metrics), r0.std ? line('Std', r0.std) : null))));
      return;
    }
    if (view === 'chart') { rc.body.replaceChildren(noteBox(shown.notes), comparisonChart('Model Comparison', rows, metrics)); return; }
    rc.body.replaceChildren(noteBox(shown.notes), h('div', { class: 'grid-tbl' }, h('table', { class: 'atbl big res' },
      h('thead', {}, h('tr', {}, ['Index', 'Model', ...metrics, 'TT (Sec)'].map(x => h('th', {}, x)))),
      h('tbody', {}, rows.map(r => h('tr', {}, h('td', {}, r.index), h('td', {}, r.model), metrics.map(m => h('td', {}, r.metrics[m].toFixed(4))), h('td', {}, r.tt.toFixed(2))))))));
  }
  function saveModel() {
    const base = lastCfg.dataset.replace(/\.csv$/i, '');
    const n = ctx.store.models().filter(m => m.name.startsWith(`${base}_ml_`)).length + 1;
    saveModelDialog(ctx, `${base}_ml_${n}`, name => {
      // 저장되는 모델은 하나: 결과 표 맨 위(현재 정렬 기준 1위) 모델
      const top = shown.single ? shown.rows[0] : sortRows(shown.rows, st.sort)[0];
      ctx.store.saveModel({ kind: 'ml', name, type: shown.type, dtype: shown.dtype, cfg: lastCfg, ops: shown.ops, live: shown.live, rows: [top], sort: st.sort,
        params: shown.single ? shown.params : paramDefaults(shown.dtype, top.index) });
      saved = true; toast('모델이 저장되었습니다', 'ok');
    });
  }
  rc.body.append(emptyState(list.length ? '학습 시작 버튼을 클릭하여 머신러닝 학습을 시작하세요' : noDataText()));
  draw();
  el.append(h('div', { class: 'pg' }, pageHeader('cpu', '머신러닝 학습', '머신러닝 모델을 구성하고 선택한 데이터로 학습을 수행합니다'),
    h('div', { class: 'pg-body stk-m' }, settingsCard('학습 설정', [c1, c2, c3], { width: 640, min: 408, cols: 'minmax(0, 1.4fr) minmax(0, 1fr) minmax(0, 1fr)' }), rc.el)));
}
