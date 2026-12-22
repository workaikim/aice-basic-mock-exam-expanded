import { h, icon, pageHeader, settingsCard, label, subLabel, colList, slider, btn, dropdown, emptyState, tcard, chartCard, chip, toast, confirmModal, pager, rawv, help, colItems } from '../ui.js';
import { applyOp, produced } from '../../core/ops.js';
import { isNull } from '../../core/stats.js';
import { names, curName, dataDropdown, noDataText } from './common.js';
import { statCards } from './basicinfo.js';

const freshForm = () => ({ imp: 'most_frequent', fill: '', scale: 'Min-Max Scaler', trans: 'quantile_transformer', tstrat: 'uniform', nq: 10, nstrat: 'Log', kstrat: 'quantile', nbins: 5, filt: 'missing_filter', mult: 1.5, plo: '0.01', phi: '0.99', enc: 'ordinal_encoder', regex: '(.*)' });

export function render(el, ctx) {
  const list = names(ctx);
  const P = ctx.state.proc && list.includes(ctx.state.proc.base) ? ctx.state.proc : (ctx.state.proc = { base: curName(ctx, list), ops: [], col: null });
  let f = freshForm(), preview = null;
  const c1 = h('div', { class: 'pc-c1' }), c2 = h('div', { class: 'pc-c2' });
  const statsCard = h('section', { class: 'card res-card st-card' }), resCard = h('section', { class: 'card res-card pr-card' });

  const baseDs = () => ctx.store.dataset(P.base);
  let memo = null; // 한 번 그릴 때 여러 번 부르므로 같은 가공 내역이면 다시 계산하지 않는다
  const work = () => {
    const ops = [...baseDs().ops, ...P.ops], key = JSON.stringify([P.base, ops]);
    if (!memo || memo.key !== key) memo = { key, ds: ctx.store.build(ops, P.base) };
    return memo.ds;
  };

  function drawC1() {
    const D = P.base ? work() : null;
    if (D && P.col && !D.columns.some(c => c.name === P.col)) P.col = null;
    c1.replaceChildren(
      label('작업 데이터 선택'), dataDropdown(ctx, P.base, v => { P.base = v; P.ops = []; P.col = null; preview = null; draw(); }),
      h('div', { class: 'hr' }),
      label('컬럼 선택'),
      colList({ items: D ? colItems(D) : [], mode: 'single', selected: P.col, height: 380, footRight: '최소 1 / 최대 1',
        onChange: v => { P.col = v; f = freshForm(); preview = null; draw(); },
        extra: it => h('button', { type: 'button', class: 'del-b', onclick: e => { e.stopPropagation(); dropCol(it.name); } }, '삭제') }),
      h('div', { class: 'go wide' }, btn('가공데이터 저장', saveData, { disabled: !D, cls: 'wide' })),
      // 잘못 가공했을 때 되돌리는 버튼 (되돌릴 것이 있을 때만 보인다)
      D && (P.ops.length || P.base !== ctx.meta.file) ? h('div', { class: 'two-b', style: { marginTop: '8px' } },
        btn('마지막 가공 취소', undo, { kind: 'line', size: 'sm', disabled: !P.ops.length }), btn('원본에서 다시 시작', restart, { kind: 'line', size: 'sm' })) : null);
  }
  const viewBtn = kind => h('div', { class: 'go' }, btn('보기', () => doPreview(kind), { size: 'sm' }));
  function undo() { const o = P.ops.pop(); if (!o) return; preview = null; toast(`${o.col} 컬럼에 마지막으로 한 가공을 취소했습니다.`, 'ok'); draw(); }
  async function restart() {
    if (!(await confirmModal('원본에서 다시 시작', ['저장하지 않은 가공 내역을 버리고 원본 데이터에서 다시 시작합니다.', '이미 저장한 가공 데이터와 모델은 그대로 남습니다.'], '다시 시작'))) return;
    ctx.store.importFile(ctx.meta.file); P.base = ctx.meta.file; P.ops = []; P.col = null; ctx.state.dataset = P.base; preview = null; f = freshForm(); draw();
  }
  function drawC2() {
    const D = P.base ? work() : null;
    const c = D && P.col ? D.columns.find(x => x.name === P.col) : null;
    if (!c) { c2.replaceChildren(h('div', { class: 'pc-ph' }, '컬럼을 선택하면 가공 설정이 표시됩니다.')); return; }
    const num = c.dtype !== 'object';
    const k = [label('결측값 대체'), dropdown(['basic_imputer'], 'basic_imputer', null, { disabled: true }), subLabel('strategy'),
      dropdown(num ? ['most_frequent', 'median', 'mean', 'constant'] : ['most_frequent', 'constant'], f.imp, v => { f.imp = v; drawC2(); })];
    if (f.imp === 'constant') k.push(subLabel('fill_value'), h('input', { class: 'txt', value: f.fill, oninput: e => { f.fill = e.target.value; } }));
    k.push(viewBtn('impute'), h('div', { class: 'hr' }));
    if (num) {
      k.push(label('Scale 조정'), dropdown(['basic_scaler'], 'basic_scaler', null, { disabled: true }), subLabel('strategy'),
        dropdown(['Min-Max Scaler', 'Standard Scaler'], f.scale, v => { f.scale = v; }), viewBtn('scale'), h('div', { class: 'hr' }));
      k.push(label('데이터 변환'), dropdown(['quantile_transformer', 'numeric_transformer', 'kbins_discretizer'], f.trans, v => { f.trans = v; drawC2(); }));
      if (f.trans === 'quantile_transformer') k.push(subLabel('strategy'), dropdown(['uniform', 'normal'], f.tstrat, v => { f.tstrat = v; }), subLabel('n_quantiles'), slider({ min: 10, max: 1000, value: f.nq, onChange: v => { f.nq = v; } }));
      if (f.trans === 'numeric_transformer') k.push(subLabel('strategy'), dropdown(['Log', 'Square Root'], f.nstrat, v => { f.nstrat = v; }));
      if (f.trans === 'kbins_discretizer') k.push(subLabel('strategy'), dropdown(['quantile', 'uniform', 'kmeans'], f.kstrat, v => { f.kstrat = v; }), subLabel('n_bins'), slider({ min: 5, max: 1000, value: f.nbins, onChange: v => { f.nbins = v; } }));
      k.push(viewBtn('trans'), h('div', { class: 'hr' }));
      k.push(label('데이터 필터링', help('결측값 또는 이상치가 있는 행을 제거합니다.')), dropdown(['missing_filter', 'iqr_filter', 'percentile_filter'], f.filt, v => { f.filt = v; drawC2(); }));
      if (f.filt === 'iqr_filter') k.push(subLabel('multiplier'), h('input', { class: 'txt', type: 'number', step: 0.1, value: f.mult, oninput: e => { f.mult = e.target.value; } }));
      if (f.filt === 'percentile_filter') k.push(subLabel('lower_limit'), dropdown(['0.01', '0.05'], f.plo, v => { f.plo = v; }), subLabel('upper_limit'), dropdown(['0.99', '0.95'], f.phi, v => { f.phi = v; }));
      k.push(viewBtn('filter'));
    } else {
      k.push(label('데이터 변환'), dropdown(['ordinal_encoder', 'onehot_encoder'], f.enc, v => { f.enc = v; }), viewBtn('encode'), h('div', { class: 'hr' }));
      k.push(label('데이터 필터링', help('결측값이 있는 행을 제거합니다.')), dropdown(['missing_filter'], 'missing_filter', null, { disabled: true }), viewBtn('filter'), h('div', { class: 'hr' }));
      k.push(label('Regex 추출'), dropdown(['Regex'], 'Regex', null, { disabled: true }), subLabel('patterns'), h('input', { class: 'txt', value: f.regex, oninput: e => { f.regex = e.target.value; } }), viewBtn('regex'));
    }
    c2.replaceChildren(...k);
  }
  function drawStats() {
    const D = P.base ? work() : null;
    const c = D && P.col ? D.columns.find(x => x.name === P.col) : null;
    statsCard.replaceChildren(h('div', { class: 'card-t' }, h('span', {}, '통계 정보'), c ? h('span', { class: 'sepd' }, chip(`대상 컬럼: ${c.name}`)) : null),
      c ? statCards(c.name, c.dtype, D.data[c.name], { chart: false }) : emptyState(list.length ? '컬럼을 선택하면 통계 정보가 표시됩니다' : noDataText()));
  }
  function drawRes() {
    resCard.replaceChildren(h('div', { class: 'card-t' }, h('span', {}, '데이터 가공 결과'), h('span', { class: 'rc-act' }, preview ? btn('적용', apply) : null)),
      preview ? preview.node : emptyState('보기 버튼을 클릭하여 데이터 가공 결과를 확인하세요'));
  }
  function opFrom(kind) {
    const col = P.col;
    if (kind === 'impute') {
      if (f.imp === 'constant') {
        const D = work(), num = D.columns.find(c => c.name === col).dtype !== 'object';
        const t = String(f.fill).trim(), text = num && t !== '' && !Number.isFinite(Number(t));
        if (t === '') toast(`fill_value가 비어 있어 기본값(${num ? '0' : 'missing'})으로 채웁니다.`);
        if (text) toast('수치형 컬럼을 글자로 채우면 새 컬럼은 문자형(object)이 됩니다.');
        return { type: 'impute', col, strategy: 'constant', fill: t === '' ? (num ? 0 : 'missing') : num && !text ? Number(t) : String(f.fill) };
      }
      return { type: 'impute', col, strategy: f.imp };
    }
    if (kind === 'scale') return { type: 'scale', col, method: f.scale === 'Min-Max Scaler' ? 'minmax' : 'standard' };
    if (kind === 'trans') {
      if (f.trans === 'quantile_transformer') return f.tstrat === 'uniform' ? { type: 'quantile', col, n_quantiles: f.nq } : { type: 'quantile', col, strategy: 'normal', n_quantiles: f.nq };
      if (f.trans === 'numeric_transformer') return f.nstrat === 'Square Root' ? { type: 'numeric', col, strategy: 'sqrt' } : { type: 'numeric', col, strategy: 'log' };
      return { type: 'kbins', col, strategy: f.kstrat, n_bins: Number(f.nbins) };
    }
    if (kind === 'encode') return { type: 'encode', col, method: f.enc === 'ordinal_encoder' ? 'ordinal' : 'onehot' };
    if (kind === 'filter') {
      if (f.filt === 'missing_filter' || work().columns.find(c => c.name === col).dtype === 'object') return { type: 'filter', col, method: 'missing' };
      if (f.filt === 'iqr_filter') {
        const t = String(f.mult).trim(), mult = t === '' || !Number.isFinite(Number(t)) ? 1.5 : Number(t);
        if (t === '') toast('multiplier가 비어 있어 기본값(1.5)을 씁니다.');
        return Math.abs(mult - 1.5) < 1e-9 ? { type: 'filter', col, method: 'iqr' } : { type: 'filter', col, method: 'iqr', mult };
      }
      return { type: 'filter', col, method: 'percentile', lower: Number(f.plo), upper: Number(f.phi) };
    }
    try { new RegExp(f.regex); } catch { toast('정규식(patterns)을 읽을 수 없습니다. 괄호 짝 등을 확인해 주세요.'); return null; }
    return { type: 'regex', col, pattern: String(f.regex) };
  }
  // 문자 값이 수천 종류면 막대도 수천 개가 되어 느려지므로 앞의 200종류만 그린다
  const capCats = v => { const x = v.filter(q => !isNull(q)); if (typeof x[0] !== 'string') return x; const k = new Set(new Set(x).size > 200 ? [...new Set(x)].slice(0, 200) : x); return x.filter(q => k.has(q)); };
  function histPair(title, a, b) {
    const cc = chartCard(title, { height: 230 });
    cc.draw([{ type: 'histogram', x: capCats(a), marker: { color: '#0b63f6' }, xaxis: 'x', yaxis: 'y', showlegend: false },
      { type: 'histogram', x: capCats(b), marker: { color: '#8d14f5' }, xaxis: 'x2', yaxis: 'y2', showlegend: false }],
    { grid: { rows: 1, columns: 2, pattern: 'independent' }, bargap: 0, margin: { l: 40, r: 10, t: 15, b: 30 }, xaxis: { domain: [0, 0.46] }, xaxis2: { domain: [0.54, 1] },
      annotations: [{ text: '→', x: 0.5, y: 0.5, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 14, color: '#999' } }] });
    return cc.el;
  }
  function boxPair(title, a, b) {
    const cc = chartCard(title, { height: 230 });
    cc.draw([{ type: 'box', y: a.filter(v => !isNull(v)), name: 'before', marker: { color: '#1f77b4' }, xaxis: 'x', yaxis: 'y', showlegend: false },
      { type: 'box', y: b.filter(v => !isNull(v)), name: 'after', marker: { color: '#ff7f0e' }, xaxis: 'x2', yaxis: 'y2', showlegend: false }],
    { grid: { rows: 1, columns: 2, pattern: 'independent' }, margin: { l: 40, r: 10, t: 15, b: 30 }, xaxis: { domain: [0, 0.46] }, xaxis2: { domain: [0.54, 1] },
      annotations: [{ text: '→', x: 0.5, y: 0.5, xref: 'paper', yref: 'paper', showarrow: false, font: { size: 14, color: '#999' } }] });
    return cc.el;
  }
  function pagedTable(title, idx, row) {
    const box = h('div');
    let page = 1;
    const draw = () => {
      const part = idx.slice((page - 1) * 10, page * 10);
      box.replaceChildren(tcard(title, ['index', 'before_value', 'after_value'], part.map(row)), idx.length > 10 ? pager(idx.length, 10, page, p => { page = p; draw(); }) : null);
    };
    draw();
    return box;
  }
  function doPreview(kind) {
    const op = opFrom(kind);
    if (!op) return;
    const D = work();
    let out;
    try { out = applyOp(D, op); } catch (e) {
      if (e.categories) return toast(`${op.col} 컬럼은 고유한 값이 ${e.categories.toLocaleString('en-US')}개라 onehot_encoder로 변환할 수 없습니다. 컬럼이나 가공 방법을 확인해 주세요.`);
      console.warn(e); return toast('이 컬럼에는 적용할 수 없는 가공입니다. 다른 컬럼이나 방법을 골라 주세요.');
    }
    const col = op.col, before = D.data[col];
    const outCols = produced(op);
    let node, msg;
    if (op.type === 'impute') {
      const nc = outCols[0], idx = [];
      before.forEach((v, i) => { if (isNull(v)) idx.push(i); });
      node = idx.length ? pagedTable('결측값 대체', idx, i => [String(i), 'null', rawv(out.data[nc][i])]) : h('div', {}, tcard('결측값 대체', ['index', 'before_value', 'after_value'], []), emptyState('결측값이 없습니다'));
      msg = `${col} 컬럼 결측치 처리가 완료되었습니다.\n적용 시 ${nc} 컬럼이 추가됩니다.`;
    } else if (op.type === 'scale') {
      node = histPair('Scale 조정', before, out.data[outCols[0]]);
      msg = `${col} 컬럼 스케일링 처리가 완료되었습니다.\n적용 시 ${outCols[0]} 컬럼이 추가됩니다.`;
    } else if (op.type === 'quantile' || op.type === 'numeric' || op.type === 'kbins' || (op.type === 'regex')) {
      node = histPair('데이터 변환', before, out.data[outCols[0]]);
      msg = `${col} 컬럼 변환 처리가 완료되었습니다.\n적용 시 ${outCols[0]} 컬럼이 추가됩니다.`;
    } else if (op.type === 'encode') {
      const added = out.columns.map(c => c.name).filter(n => !D.columns.some(c => c.name === n));
      const idx = Array.from({ length: D.rows }, (_, i) => i);
      node = pagedTable('데이터 변환', idx, i => [String(i), rawv(before[i]), added.length === 1 ? rawv(out.data[added[0]][i]) : added.map(a => `${a}=${rawv(out.data[a][i])}`).join(', ')]);
      msg = `${col} 컬럼 변환 처리가 완료되었습니다.\n적용 시 ${added.length > 3 ? `${added.slice(0, 3).join(', ')} 외 ${added.length - 3}개` : added.join(', ')} 컬럼이 추가됩니다.`;
    } else {
      node = tcard('데이터 필터링', ['항목', { t: '값', align: 'r' }], [['가공 전 행 수', D.rows.toLocaleString('en-US')], ['가공 후 행 수', out.rows.toLocaleString('en-US')], ['제거된 행 수', (D.rows - out.rows).toLocaleString('en-US')]], { cls: 'w-q' });
      msg = `${col} 컬럼 필터링 처리가 완료되었습니다.\n적용 시 ${D.rows - out.rows}개 행이 제거됩니다.`;
      if (!out.rows && D.rows) toast('적용하면 남는 행이 없습니다. 적용한 뒤에도 [마지막 가공 취소]로 되돌릴 수 있습니다.');
    }
    preview = { op, node };
    toast(msg);
    drawRes();
  }
  function apply() {
    if (!preview) return;
    const op = preview.op;
    P.ops = P.ops.filter(o => !(o.type === op.type && o.col === op.col && op.type !== 'filter'));
    P.ops.push(op);
    preview = null;
    toast('가공이 적용되었습니다.', 'ok');
    draw();
  }
  async function dropCol(name) {
    if (!(await confirmModal('컬럼 삭제', [`${name} 컬럼을 삭제하시겠습니까?`], '삭제'))) return;
    P.ops.push({ type: 'drop', col: name });
    P.col = null; preview = null;
    toast(`${name} 컬럼이 삭제되었습니다.`, 'ok');
    draw();
  }
  function saveData() {
    if (!P.ops.length) return toast('저장할 가공 내역이 없습니다. 가공 방법을 [보기]로 확인한 뒤 [적용]하고 저장하세요.');
    const name = ctx.store.saveProcessed(P.base, work().ops);
    toast(`${name} 파일이 저장되었습니다.`, 'ok');
    P.base = name; P.ops = []; ctx.state.dataset = name; preview = null;
    draw();
  }
  function draw() { drawC1(); drawC2(); drawStats(); drawRes(); }
  draw();
  el.append(h('div', { class: 'pg' }, pageHeader('factory', '데이터 가공', '결측값 처리, 이상치 처리 등 데이터 전처리를 수행합니다'),
    h('div', { class: 'pg-body stk-s' }, settingsCard('가공 설정', [c1, c2], { width: 480, wide: true }), h('div', { class: 'pg-stack' }, statsCard, resCard))));
}
