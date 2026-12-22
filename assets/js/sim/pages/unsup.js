import { h, pageHeader, settingsCard, resultCard, label, colList, allToggle, slider, btn, dropdown, emptyState, modal } from '../ui.js';
import { names, curName, dataDropdown, noDataText } from './common.js';

export function render(el, ctx) {
  const list = names(ctx);
  const st = { name: curName(ctx, list), kind: '차원축소', algo: 'PCA', cols: null, cat: null, range: 1000 };
  const rc = resultCard('비지도학습 분석 결과');
  const c1 = h('div'), c2 = h('div');
  function drawSet() {
    const D = st.name ? ctx.store.dataset(st.name) : null;
    const nums = D ? D.columns.filter(c => c.dtype !== 'object').map(c => ({ name: c.name, dtype: c.dtype })) : [];
    const cats = D ? D.columns.filter(c => c.dtype === 'object').map(c => ({ name: c.name, dtype: c.dtype })) : [];
    if (D && !st.cols) st.cols = nums.map(i => i.name);
    const allOn = D && st.cols.length === nums.length;
    c1.replaceChildren(label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; st.cols = null; drawSet(); rc.chip(`대상 데이터: ${v}`); }),
      label('비지도 학습 선택'), dropdown(['차원축소', '군집분석'], st.kind, v => { st.kind = v; st.algo = v === '차원축소' ? 'PCA' : 'KMeans'; drawSet(); }),
      label('컬럼 선택', D ? allToggle(allOn, () => { st.cols = allOn ? [] : nums.map(i => i.name); drawSet(); }) : null),
      colList({ items: nums, mode: 'multi', selected: st.cols || [], onChange: v => { st.cols = v; drawSet(); }, height: 300 }));
    c2.replaceChildren(label('알고리즘'), dropdown(st.kind === '차원축소' ? ['PCA', 'TSNE'] : ['KMeans', 'DBSCAN'], st.algo, v => { st.algo = v; }),
      label('범주 선택'), colList({ items: cats, mode: 'single', toggle: true, selected: st.cat, onChange: v => { st.cat = v; drawSet(); }, height: 170, footRight: '최대 1' }),
      h('div', { class: 'hr' }), label('행 범위'), D ? slider({ min: 1, max: D.rows, value: Math.min(st.range, D.rows), onChange: v => { st.range = v; } }) : null,
      h('div', { class: 'go' }, btn('분석하기', () => modal('알림', h('p', {}, '모의고사 환경에서는 비지도학습 분석을 지원하지 않습니다. (AICE BASIC 시험 범위 외)'), [['확인', null, 'primary']]), { disabled: !D })));
  }
  rc.chip(st.name ? `대상 데이터: ${st.name}` : '');
  rc.body.append(emptyState(list.length ? '분석하기 버튼을 클릭하여 비지도학습 분석을 시작하세요' : noDataText()));
  drawSet();
  el.append(h('div', { class: 'pg' }, pageHeader('area', '비지도학습 분석', '차원축소와 군집분석을 통해 데이터의 숨겨진 패턴을 발견합니다'),
    h('div', { class: 'pg-body stk-s' }, settingsCard('비지도학습 설정', [c1, c2], { width: 480, wide: true }), rc.el)));
}
