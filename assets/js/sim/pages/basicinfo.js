import { h, icon, pageHeader, settingsCard, resultCard, label, colList, allToggle, slider, btn, emptyState, tcard, chartCard, sectionChip, spinner, wait, nf, nfSum, f2, pct, roundHU, sliceDs, colItems, toast } from '../ui.js';
import { colStats, isNull } from '../../core/stats.js';
import { names, curName, dataDropdown, noDataText } from './common.js';

const R = { align: 'r' };
export function overview(ds, cols) {
  let missing = 0;
  for (const c of cols) for (const v of ds.data[c.name]) if (isNull(v)) missing++;
  const seen = new Set(); let dup = 0;
  for (let i = 0; i < ds.rows; i++) {
    const k = JSON.stringify(cols.map(c => ds.data[c.name][i]));
    if (seen.has(k)) dup++; else seen.add(k);
  }
  const cells = ds.rows * cols.length;
  const num = cols.filter(c => c.dtype !== 'object').length;
  return {
    info: [['num_of_obs', nf(ds.rows)], ['num_of_var', nf(cols.length)], ['missing_cell', nf(missing)], ['missing_cell_ratio', pct(cells ? (missing / cells) * 100 : 0)],
      ['duplicated_rows', nf(dup)], ['duplicated_rows_ratio', pct(ds.rows ? (dup / ds.rows) * 100 : 0)]],
    types: [['numeric', num], ['object', cols.length - num], ['category', 0], ['datetime', 0], ['timedeltas', 0], ['boolean', 0]],
  };
}

// 컬럼 1개에 대한 카드 묶음(기술통계·분위수·최빈값·히스토그램/바차트) — 데이터 가공 화면과 공용
const p2 = v => (v === null || v === undefined ? 'NaN' : roundHU(v, 2).toFixed(2)); // 행이 0개면 비율을 낼 수 없다
export function statCards(name, dtype, values, { chart = true } = {}) {
  const s = colStats(values, dtype);
  const isNum = dtype !== 'object';
  const cards = [];
  if (isNum) {
    const L = [['size', nf(s.size)], ['distinct', nf(s.distinct)], ['distinct(%)', p2(s.distinct_pct)], ['missing', nf(s.missing)], ['missing(%)', p2(s.missing_pct)], ['zeros', nf(s.zeros)], ['zeros(%)', p2(s.zeros_pct)]];
    const Rr = [['mean', f2(s.mean)], ['median', f2(s.median)], ['sum', nfSum(s.sum)], ['sd', f2(s.sd)], ['skewness', f2(s.skewness)], ['minimum', f2(s.minimum)], ['maximum', f2(s.maximum)]];
    cards.push(tcard('기술통계', ['항목', { t: '값', align: 'r' }, '항목', { t: '값', align: 'r' }], L.map((l, i) => [l[0], l[1], Rr[i][0], Rr[i][1]]), { cls: 'w-stat' }));
    cards.push(tcard('분위수', ['항목', { t: '값', align: 'r' }], [['min', s.min], ['5th_per', s.p5], ['q1', s.q1], ['median', s.median], ['q3', s.q3], ['95th_per', s.p95], ['max', s.max]].map(([k, v]) => [k, f2(v)]), { cls: 'w-q' }));
  } else {
    cards.push(tcard('기술통계', ['항목', { t: '값', align: 'r' }], [['size', nf(s.size)], ['distinct', nf(s.distinct)], ['distinct(%)', p2(s.distinct_pct)], ['missing', nf(s.missing)], ['missing(%)', p2(s.missing_pct)]], { cls: 'w-q' }));
  }
  const top = tcard('', ['값', { t: '빈도', align: 'r' }, { t: '비율', align: 'r' }], s.top5.map(([v, n, p]) => [String(v), nf(n), pct(p)]), { cls: 'w-top' });
  top.prepend(h('div', { class: 'tc-t' }, '최빈값 (상위 5개)', icon('search', 'tc-ic')));
  cards.push(top);
  if (!chart) return h('div', { class: 'stat-blk' }, h('div', { class: 'stat-row' }, cards));
  const cc = chartCard(isNum ? '히스토그램' : '바차트', { height: 300, cls: 'w-chart' });
  if (isNum) cc.draw([{ type: 'histogram', x: values.filter(v => !isNull(v)), marker: { color: '#636efa', line: { color: '#fff', width: 1 } } }], { margin: { l: 60, r: 20, t: 16, b: 50 }, xaxis: { title: { text: name } }, yaxis: { title: { text: 'count' } }, bargap: 0 });
  else {
    const t = s.top5.slice().reverse();
    cc.draw([{ type: 'bar', orientation: 'h', y: t.map(x => String(x[0])), x: t.map(x => x[1]), marker: { color: '#636efa' } }], { margin: { l: 70, r: 10, t: 10, b: 40 }, yaxis: { title: { text: 'category' } }, xaxis: { title: { text: 'count' } } });
  }
  // 실제 AIDU: 표 3개가 한 줄, 히스토그램/바차트는 그 아래 전체 폭
  return h('div', { class: 'stat-blk' }, h('div', { class: 'stat-row' }, cards), cc.el);
}

export function render(el, ctx) {
  const list = names(ctx);
  const st = { name: curName(ctx, list), cols: null, range: 1000 };
  const rc = resultCard('기초 정보 분석 결과');
  const ds = () => ctx.store.dataset(st.name);
  const set = h('div');
  function drawSet() {
    const D = st.name ? ds() : null;
    if (D && !st.cols) st.cols = D.columns.map(c => c.name);
    const items = D ? colItems(D) : [];
    const allOn = D && st.cols.length === items.length;
    set.replaceChildren(
      label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; st.cols = null; drawSet(); rc.chip(`대상 데이터: ${v}`); }),
      h('div', { class: 'hr' }),
      label('컬럼 선택', D ? allToggle(allOn, () => { st.cols = allOn ? [] : items.map(i => i.name); drawSet(); }) : null),
      colList({ items, mode: 'multi', selected: st.cols || [], onChange: v => { st.cols = v; drawSet(); }, height: 280 }),
      h('div', { class: 'hr' }),
      label('데이터 범위'), D ? slider({ min: 0, max: D.rows, value: Math.min(st.range, D.rows), onChange: v => { st.range = v; } }) : null,
      h('div', { class: 'hr' }),
      h('div', { class: 'go' }, btn('분석하기', run, { disabled: !D })));
  }
  async function run() {
    const D = ds(); if (!D) return;
    const cols = D.columns.filter(c => st.cols.includes(c.name));
    if (!cols.length) return toast('컬럼을 1개 이상 선택하세요.');
    const done = spinner('분석 중입니다...'); await wait(500); done();
    const S = sliceDs(D, Math.max(1, Math.min(st.range, D.rows)));
    const o = overview(S, cols), card = c => [sectionChip(c.name), statCards(c.name, c.dtype, S.data[c.name])];
    rc.body.replaceChildren(
      sectionChip('전체'),
      h('div', { class: 'stat-row' }, tcard('데이터 정보', ['항목', { t: '값', align: 'r' }], o.info, { cls: 'w-info' }), tcard('유형', ['타입', { t: '개수', align: 'r' }], o.types.map(([k, v]) => [k, nf(v)]), { cls: 'w-type' })),
      ...cols.slice(0, 6).flatMap(card));
    // 컬럼이 많으면 몇 개씩 나눠 그려 화면이 멈추지 않게 한다
    const box = rc.body, mark = box.firstElementChild;
    for (let i = 6; i < cols.length; i += 6) { await wait(30); if (box.firstElementChild !== mark || !box.isConnected) return; box.append(...cols.slice(i, i + 6).flatMap(card)); }
  }
  rc.chip(st.name ? `대상 데이터: ${st.name}` : '');
  rc.body.append(emptyState(list.length ? '분석하기 버튼을 클릭하여 데이터를 분석하세요' : noDataText()));
  drawSet();
  el.append(h('div', { class: 'pg' }, pageHeader('line', '기초 정보 분석', '데이터에 대한 기본적인 통계 정보와 시각화를 제공합니다'),
    h('div', { class: 'pg-body' }, settingsCard('분석 설정', [set], { width: 250 }), rc.el)));
}
