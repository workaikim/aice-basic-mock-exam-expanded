import { h, pageHeader, settingsCard, resultCard, label, colList, btn, dropdown, emptyState, tcard, toast, errorModal, modal, confirmModal, spinner, wait, pager, cell, chartCard } from '../ui.js';
import { predictLinear, CLS_METRICS, REG_METRICS, trainingParams } from './mlcfg.js';
import { mean, nonNull, isNull } from '../../core/stats.js';
import { names, curName, dataDropdown } from './common.js';
import { comparisonChart, evalTabs, USE_TABS } from './ml.js';
import { dlLog } from './dl.js';

export function render(el, ctx) {
  const list = names(ctx);
  const st = { name: curName(ctx, list), model: null, mode: 'result', pred: null, index: true, sim: {}, impOut: null };
  const rc = resultCard('모델 활용 결과');
  const infoCard = h('section', { class: 'card info-card' });
  const c1 = h('div'), c2 = h('div');
  const models = () => ctx.store.models();
  const cur = () => models().find(m => m.name === st.model);
  if (models().length) st.model = models()[models().length - 1].name;
  const empty = () => rc.body.replaceChildren(emptyState('분석 버튼을 클릭하여 모델 활용 결과를 확인하세요'));

  // AIDU 모델 정보의 Type 표기: 머신러닝 categorical, 딥러닝 category
  const catWord = m => (m.kind === 'dl' ? 'category' : 'categorical');
  const featType = (m, n) => { const ds = ctx.store.dataset(m.cfg.dataset); const c = ds && ds.columns.find(x => x.name === n); return c && c.dtype === 'object' ? catWord(m) : 'numerical'; };
  // 변수 영향도: {출력 변수: [[컬럼, 값], ...]} (예전 형식 [[컬럼, 값]]도 받는다)
  const impOf = m => { const v = m.result && m.result.importance; return !v ? {} : Array.isArray(v) ? { [m.cfg.out]: v } : v; };
  const training = m => (m.kind === 'dl'
    ? [['epochs', m.cfg.epochs], ['batch_size', m.cfg.batch], ['early_stop', m.cfg.earlyStop], ['optimizer', m.cfg.optimizer], ['learning_rate', m.cfg.lr], ['n_fold', 1]]
    : trainingParams(m.dtype || (m.type === 'classification' ? 'Categorical' : 'Numeric'), m.rows[0].index, m.params));
  function drawInfo() {
    const m = cur();
    infoCard.replaceChildren(h('div', { class: 'card-t' }, h('span', {}, '모델 정보')),
      m ? h('div', { class: 'info-b' },
        tcard('Input Features', ['Name', { t: 'Type', align: 'r' }], [...m.cfg.inputs].sort().map(n => [n, featType(m, n)])),
        tcard('Output Features', ['Name', { t: 'Type', align: 'r' }], [[m.cfg.out, m.type === 'classification' ? catWord(m) : 'numerical']]),
        tcard('Training', ['Name', { t: 'Value', align: 'r' }], training(m).map(([k, v]) => [k, String(v)]))) : emptyState('저장된 모델이 없습니다'));
  }
  function draw() {
    const m = cur();
    const mb = (k, t) => h('button', { type: 'button', class: 'use-b' + (st.mode === k ? ' on' : ''), onclick: () => { st.mode = k; draw(); empty(); } }, t);
    c1.replaceChildren(label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; }),
      label('모델 선택'), dropdown(models().map(x => x.name), st.model, v => { st.model = v; st.sim = {}; draw(); drawInfo(); empty(); }, { placeholder: '저장된 모델이 없습니다', disabled: !models().length }),
      h('div', { class: 'two-b' }, btn('삭제', delModel, { kind: 'danger', size: 'sm', disabled: !m }), btn('다운로드', () => modal('알림', h('p', {}, '모의고사 환경에서는 모델 다운로드를 지원하지 않습니다.'), [['확인', null, 'primary']]), { size: 'sm', disabled: !m })),
      h('div', { class: 'hr' }), label('활용 선택'), h('div', { class: 'use-bs' }, mb('result', '모델 학습 결과'), m && m.kind === 'dl' ? mb('imp', '변수 영향도 확인') : null, mb('sim', '시뮬레이션'), mb('pred', '예측하기')));
    if (st.mode === 'imp' && !(m && m.kind === 'dl')) st.mode = 'result';
    if (st.mode === 'result') c2.replaceChildren(label('모델 학습 결과'), h('div', { class: 'go' }, btn('분석하기', showResult, { disabled: !m })));
    else if (st.mode === 'imp') {
      const outs = Object.keys(impOf(m));
      if (!outs.includes(st.impOut)) st.impOut = outs[0] || null;
      c2.replaceChildren(label('출력 변수'), dropdown(outs, st.impOut, v => { st.impOut = v; }),
        label('입력 변수'), colList({ items: [...m.cfg.inputs].sort().map(n => ({ name: n })), mode: 'single', selected: null, onChange: () => {}, height: 230 }),
        h('div', { class: 'go' }, btn('분석하기', showImportance, { disabled: !st.impOut })));
    }
    else if (st.mode === 'sim') c2.replaceChildren(...simForm(m));
    else {
      c2.replaceChildren(label('예측 데이터 목록'), colList({ items: list.map(n => ({ name: n })), mode: 'single', selected: st.pred, onChange: v => { st.pred = v; draw(); }, footRight: '최대 1', height: 160 }),
        h('div', { class: 'hr' }), label('인덱스 표시'),
        h('label', { class: 'rad' + (st.index ? ' on' : '') }, h('input', { type: 'checkbox', checked: st.index, onchange: e => { st.index = e.target.checked; draw(); } }), h('span', { class: 'rd' }), '인덱스 컬럼 표시'),
        h('div', { class: 'go' }, btn('예측하기', predict, { disabled: !(m && st.pred) })));
    }
  }
  function simForm(m) {
    if (!m) return [label('시뮬레이션'), emptyState('저장된 모델이 없습니다')];
    const ds = ctx.store.dataset(m.cfg.dataset);
    const fields = [...m.cfg.inputs].sort().map(n => {
      const c = ds.columns.find(x => x.name === n);
      if (c.dtype === 'object') {
        const cats = [...new Set(nonNull(ds.data[n]))].sort();
        if (st.sim[n] === undefined) st.sim[n] = cats[0];
        return [h('div', { class: 'sim-l' }, n), dropdown(cats, st.sim[n], v => { st.sim[n] = v; })];
      }
      if (st.sim[n] === undefined) st.sim[n] = 0;
      return [h('div', { class: 'sim-l' }, n), h('input', { class: 'txt', type: 'number', value: st.sim[n], oninput: e => { st.sim[n] = e.target.value; } })];
    });
    return [label('시뮬레이션', h('label', { class: 'rad mini' }, h('input', { type: 'checkbox' }), h('span', { class: 'rd' }), '수동')),
      h('div', { class: 'sim-box' }, fields), h('div', { class: 'go' }, btn('시뮬레이션', () => simulate(m)))];
  }
  async function showResult() {
    const m = cur(); if (!m) return;
    const done = spinner('분석 중입니다...'); await wait(500); done();
    if (m.kind === 'ml') {
      const metrics = m.type === 'classification' ? CLS_METRICS : REG_METRICS;
      const hold = m.rows[0] && m.rows[0].holdout;
      // 분류: AIDU처럼 Classification Report · Confusion Matrix · Precision Recall · AUC(ROC Curve) 탭
      rc.body.replaceChildren(m.type === 'classification' && hold ? evalTabs(hold, USE_TABS)
        : comparisonChart(m.type === 'classification' ? 'Classification Model Comparison' : 'Regression Model Comparison', m.rows, metrics, 460));
    } else {
      rc.body.replaceChildren(h('div', { class: 'dl-log' }, h('span', { class: 'lg-pill' }, 'evaluation'), h('pre', { class: 'lg-pre' }, m.result.text)));
    }
  }
  async function showImportance() {
    const m = cur(); if (!m) return;
    const rows = impOf(m)[st.impOut]; if (!rows) return;
    const done = spinner('분석 중입니다...'); await wait(500); done();
    const top = rows.slice(0, 5);
    const cc = chartCard(`${st.impOut} 변수의 상위 5개 변수의 영향도`, { height: 300 });
    cc.draw([{ type: 'bar', x: top.map(r => r[0]), y: top.map(r => r[1]), marker: { color: '#636efa' }, hovertemplate: '%{x}<br>%{y:.4f}<extra></extra>' }],
      { xaxis: { type: 'category' }, yaxis: { title: { text: st.impOut } }, margin: { l: 60, r: 20, t: 20, b: 40 } });
    rc.body.replaceChildren(cc.el, tcard('영향도 결과', ['Column', { t: 'Value', align: 'r' }], rows.map(([c, v]) => [c, v.toFixed(4)])));
  }
  const lrRow = m => m.kind === 'ml' && m.rows.find(r => r.index === 'lr');
  const same = (m, a, b, n) => (featType(m, n) === 'numerical' ? Math.abs(Number(a) - Number(b)) < 1e-9 : String(a) === String(b));
  async function simulate(m) {
    const row = lrRow(m);
    const done = spinner('시뮬레이션 중입니다...'); await wait(500); done();
    if (m.kind === 'dl') {
      for (const n of m.cfg.inputs) if (featType(m, n) === 'numerical' && (st.sim[n] === '' || !Number.isFinite(Number(st.sim[n])))) return errorModal('입력값을 확인해 주세요.', '알림');
      const hit = (m.result.sims || []).find(s => m.cfg.inputs.every(n => n in s.inputs && same(m, st.sim[n], s.inputs[n], n)));
      if (!hit) return errorModal('시뮬레이션 중 오류가 발생했습니다. (모의고사 환경에서 딥러닝 모델은 문제에 제시된 입력값 조합만 시뮬레이션할 수 있습니다. 입력값을 다시 확인하세요)');
      const o = m.cfg.out, f6 = v => Number(v).toFixed(6);
      let rows = [[`${o}_predictions`, m.type === 'classification' ? String(hit.pred) : Number(hit.pred).toFixed(4)]];
      if (m.type === 'classification') {
        // AIDU(딥러닝): 예측값, 클래스별 확률 목록, 예측 클래스 확률, 클래스별 확률 (<UNK>는 이 모의 모델에 없는 클래스라 0)
        const P = hit.probs || { [String(hit.pred)]: hit.proba };
        const cls = Object.keys(P);
        rows = rows.concat([[`${o}_probabilities`, [0, ...cls.map(c => P[c])].map(f6).join(',')], [`${o}_probability`, f6(Math.max(...cls.map(c => P[c])))],
          [`${o}_probabilities_<UNK>`, f6(0)], ...cls.map(c => [`${o}_probabilities_${c}`, f6(P[c])])]);
      }
      rc.body.replaceChildren(tcard('시뮬레이션 결과', ['속성', { t: '값', align: 'r' }], rows));
      toast('시뮬레이션이 완료되었습니다', 'ok');
      return;
    }
    if (!row) return errorModal('시뮬레이션 중 오류가 발생했습니다. (모의고사 환경에서 머신러닝 모델은 Logistic/Linear Regression 모델만 시뮬레이션할 수 있습니다)');
    const vals = {};
    for (const n of m.cfg.inputs) {
      const v = st.sim[n];
      if (featType(m, n) === 'numerical' && (v === '' || !Number.isFinite(Number(v)))) return errorModal('입력값을 확인해 주세요.', '알림');
      vals[n] = v;
    }
    const p = predictLinear(row, vals, m.type);
    // AIDU(머신러닝): 속성 | 값 — 예측값 한 줄
    rc.body.replaceChildren(tcard('시뮬레이션 결과', ['속성', { t: '값', align: 'r' }], [[m.cfg.out, m.type === 'classification' ? String(p.label) : p.value.toFixed(4)]]));
    toast('시뮬레이션이 완료되었습니다', 'ok');
  }
  async function predict() {
    const m = cur(); const row = lrRow(m);
    const ds = ctx.store.dataset(st.pred);
    const done = spinner('예측 중입니다...'); await wait(700); done();
    if (!row || m.cfg.inputs.some(n => !ds.columns.some(c => c.name === n))) return errorModal('예측 중 오류가 발생했습니다. 모델의 입력 컬럼과 예측 데이터의 컬럼을 확인해 주세요.');
    const preds = [];
    for (let i = 0; i < ds.rows; i++) {
      const vals = {}; let bad = false;
      for (const n of m.cfg.inputs) { const v = ds.data[n][i]; if (isNull(v)) bad = true; vals[n] = v; }
      if (bad) { preds.push(null); continue; }
      const p = predictLinear(row, vals, m.type);
      preds.push(m.type === 'classification' ? p.label : Number(p.value.toFixed(4)));
    }
    const cols = [...m.cfg.inputs];
    let page = 1;
    const drawP = () => {
      const r = [];
      for (let i = (page - 1) * 10; i < Math.min(ds.rows, page * 10); i++) r.push(h('tr', {}, st.index ? h('td', {}, i) : null, cols.map(c => h('td', {}, cell(ds.data[c][i], (ds.columns.find(x => x.name === c) || {}).dtype))), h('td', { class: 'pred' }, cell(preds[i]))));
      rc.body.replaceChildren(h('div', { class: 'grid-tbl' }, h('table', { class: 'atbl big' }, h('thead', {}, h('tr', {}, st.index ? h('th', {}, '') : null, cols.map(c => h('th', {}, c)), h('th', {}, `${m.cfg.out}_predict`))), h('tbody', {}, r))),
        pager(ds.rows, 10, page, p => { page = p; drawP(); }));
    };
    drawP();
    toast('예측이 완료되었습니다', 'ok');
  }
  async function delModel() {
    const m = cur(); if (!m) return;
    if (!(await confirmModal('모델 삭제', [`${m.name} 모델을 삭제하시겠습니까?`], '삭제'))) return;
    ctx.store.deleteModel(m.name);
    st.model = models().length ? models()[models().length - 1].name : null;
    toast('모델이 삭제되었습니다', 'ok');
    draw(); drawInfo(); empty();
  }
  empty(); draw(); drawInfo();
  el.append(h('div', { class: 'pg' }, pageHeader('rocket', 'AI 모델 활용', '학습된 모델을 활용하여 분석, 예측, 시뮬레이션 등을 수행합니다'),
    h('div', { class: 'pg-body use-l' }, settingsCard('활용 설정', [c1, c2], { width: 385 }), infoCard, rc.el)));
}
