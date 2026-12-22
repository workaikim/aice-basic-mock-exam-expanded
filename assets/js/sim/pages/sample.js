import { h, pageHeader, settingsCard, resultCard, label, colList, allToggle, slider, btn, emptyState, pager, spinner, wait, cell, colItems, toast } from '../ui.js';
import { names, curName, dataDropdown, noDataText } from './common.js';

export function render(el, ctx) {
  const list = names(ctx);
  const st = { name: curName(ctx, list), cols: null, range: 1000, index: false };
  const rc = resultCard('데이터 샘플 결과');
  const c1 = h('div'), c2 = h('div');
  const ds = () => ctx.store.dataset(st.name);
  function drawSet() {
    const D = st.name ? ds() : null;
    if (D && !st.cols) st.cols = D.columns.map(c => c.name);
    const items = D ? colItems(D) : [];
    const allOn = D && st.cols.length === items.length;
    c1.replaceChildren(label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; st.cols = null; drawSet(); rc.chip(`대상 데이터: ${v}`); }),
      label('컬럼 선택', D ? allToggle(allOn, () => { st.cols = allOn ? [] : items.map(i => i.name); drawSet(); }) : null),
      colList({ items, mode: 'multi', selected: st.cols || [], onChange: v => { st.cols = v; drawSet(); }, height: 405 }));
    c2.replaceChildren(label('데이터 범위'), D ? slider({ min: 1, max: D.rows, value: Math.min(st.range, D.rows), onChange: v => { st.range = v; } }) : null,
      h('div', { class: 'hr' }), label('인덱스 표시'),
      h('label', { class: 'rad' + (st.index ? ' on' : '') }, h('input', { type: 'checkbox', checked: st.index, onchange: e => { st.index = e.target.checked; drawSet(); } }), h('span', { class: 'rd' }), '인덱스 컬럼 표시'),
      h('div', { class: 'go' }, btn('분석하기', run, { disabled: !D })));
  }
  async function run() {
    const D = ds(); if (!D) return;
    if (!st.cols.length) return toast('컬럼을 1개 이상 선택하세요.');
    const done = spinner('조회 중입니다...'); await wait(350); done();
    const n = Math.min(Math.max(1, st.range), D.rows);
    const cols = D.columns.filter(c => st.cols.includes(c.name));
    let page = 1;
    const draw = () => {
      const rows = [];
      for (let i = (page - 1) * 10; i < Math.min(n, page * 10); i++) rows.push(h('tr', {}, st.index ? h('td', {}, i) : null, cols.map(c => h('td', {}, cell(D.data[c.name][i], c.dtype)))));
      rc.body.replaceChildren(h('div', { class: 'grid-tbl' }, h('table', { class: 'atbl big' },
        h('thead', {}, h('tr', {}, st.index ? h('th', {}, '') : null, cols.map(c => h('th', {}, c.name)))), h('tbody', {}, rows))),
      pager(n, 10, page, p => { page = p; draw(); }));
    };
    draw();
  }
  rc.chip(st.name ? `대상 데이터: ${st.name}` : '');
  rc.body.append(emptyState(list.length ? '조회하기 버튼을 클릭하여 데이터를 조회하세요' : noDataText()));
  drawSet();
  el.append(h('div', { class: 'pg' }, pageHeader('list', '데이터 샘플 보기', '원본 데이터를 페이지 단위로 조회하고 탐색합니다'),
    h('div', { class: 'pg-body stk-s' }, settingsCard('조회 설정', [c1, c2], { width: 480, wide: true }), rc.el)));
}
