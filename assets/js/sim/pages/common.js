// 페이지 공통: 데이터 선택 상태, 데이터 없음 안내, 저장되지 않은 모델 이동 확인
import { h, confirmModal, dropdown } from '../ui.js';

export function names(ctx) { return ctx.store.imported(); }
export function curName(ctx, list = names(ctx)) {
  if (ctx.state.dataset && list.includes(ctx.state.dataset)) return ctx.state.dataset;
  return list.length ? list[list.length - 1] : null;
}
export function dataDropdown(ctx, value, onChange) {
  const list = names(ctx);
  return dropdown(list, value, v => { ctx.state.dataset = v; onChange(v); }, { placeholder: list.length ? '데이터를 선택하세요' : '데이터가 없습니다', disabled: !list.length });
}
export function noDataText() { return '데이터 가져오기에서 데이터를 먼저 가져오세요'; }
export function unsavedGuard() {
  return confirmModal('저장되지 않은 학습 모델', ['최근 학습된 모델이 저장되지 않았습니다.', '지금 이동하면 저장되지 않은 결과가 사라집니다.', '이동하시겠습니까?']);
}
export function body(el, header, ...cards) {
  el.append(h('div', { class: 'pg' }, header, h('div', { class: 'pg-body' }, ...cards)));
}

// Output / Input / 제외 컬럼 3단 목록 + 이동 화살표 (머신러닝·딥러닝 공용)
// st: { out, excl: [], hi: {list, name} }
import { colList as _cl, icon as _ic, label as _lb } from '../ui.js';
export function inputsOf(D, st) { return D ? D.columns.filter(c => c.name !== st.out && !st.excl.includes(c.name)).map(c => c.name) : []; }
export function ioLists(D, st, redraw, onOutSet) {
  const item = n => { const c = D.columns.find(x => x.name === n); return { name: n, dtype: c.dtype }; };
  const ins = inputsOf(D, st);
  const hiOf = l => (st.hi && st.hi.list === l ? st.hi.name : null);
  const pickH = l => v => { st.hi = v ? { list: l, name: v } : null; redraw(); };
  const arrow = (dir, on, fn) => h('button', { type: 'button', class: 'arw' + (on ? ' on' : ''), disabled: !on, onclick: fn }, _ic(dir));
  const toIn = () => { st.hi = { list: 'in', name: st.out }; st.out = null; redraw(); };
  const toOut = () => { const n = st.hi.name; st.out = n; st.hi = { list: 'out', name: n }; if (onOutSet) onOutSet(n); redraw(); };
  const toEx = () => { const n = st.hi.name; st.excl = [...st.excl, n]; st.hi = { list: 'ex', name: n }; redraw(); };
  const exToIn = () => { const n = st.hi.name; st.excl = st.excl.filter(x => x !== n); st.hi = { list: 'in', name: n }; redraw(); };
  return [
    _lb('Output 컬럼'), _cl({ items: st.out ? [item(st.out)] : [], mode: 'single', selected: hiOf('out'), onChange: pickH('out'), footRight: '최대 1', height: 50 }),
    h('div', { class: 'arws' }, arrow('down', !!st.out, toIn), arrow('up', !!hiOf('in') && !st.out, toOut)),
    _lb('Input 컬럼'), _cl({ items: ins.map(item), mode: 'single', selected: hiOf('in'), onChange: pickH('in'), footRight: '최대 1', height: 148 }),
    h('div', { class: 'arws' }, arrow('up', !!hiOf('ex'), exToIn), arrow('down', !!hiOf('in'), toEx)),
    _lb('제외 컬럼'), _cl({ items: st.excl.map(item), mode: 'single', selected: hiOf('ex'), onChange: pickH('ex'), footRight: '최대 1', height: 110 }),
  ];
}
// 모델 저장 대화상자 (AIDU: 저장된 모델 목록 + 다른 이름으로 저장, 같은 이름이면 덮어쓰기)
import { modal as _modal } from '../ui.js';
export function saveModelDialog(ctx, defName, onSave) {
  const models = ctx.store.models();
  const warn = h('div', { class: 'warn-t' });
  const inp = h('input', { class: 'txt', value: defName });
  let okBtn;
  const check = () => {
    const dup = models.some(m => m.name === inp.value.trim());
    warn.textContent = dup ? '이미 존재하는 모델 이름입니다' : '';
    inp.classList.toggle('warn', dup);
    if (okBtn) okBtn.textContent = dup ? '덮어쓰기' : '저장';
  };
  inp.addEventListener('input', check);
  _modal('모델 저장', h('div', { class: 'sm-dlg' },
    h('div', { class: 'sec-l' }, '저장된 모델 목록'),
    h('div', { class: 'sm-list' }, models.length ? models.map(m => h('div', {}, m.name)) : h('div', { class: 'muted' }, '저장된 모델이 없습니다')),
    h('div', { class: 'sec-l' }, '다른 이름으로 저장'), inp, warn),
  [['취소'], ['저장', () => { const n = inp.value.trim(); if (!n) return false; onSave(n); }, 'primary']], { closeX: true, cls: 'sm' });
  okBtn = document.querySelector('.a-modal.sm .am-f .abtn.primary');
  check();
}
