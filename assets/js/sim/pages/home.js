import { h, icon, pageHeader } from '../ui.js';

const d2 = n => String(n).padStart(2, '0');
export const fmtDate = t => { const d = new Date(t); const hh = d.getHours(); return `${d.getFullYear()}. ${d2(d.getMonth() + 1)}. ${d2(d.getDate())}. ${hh < 12 ? '오전' : '오후'} ${d2(hh % 12 || 12)}:${d2(d.getMinutes())}`; };

const ymd = t => { const d = new Date(t); return `${String(d.getFullYear()).slice(2)}-${d2(d.getMonth() + 1)}-${d2(d.getDate())}`; };

export function render(el, ctx) {
  const files = ctx.store.imported();
  const btn = (ic, label, on) => h('button', { type: 'button', class: 'home-b' + (on ? '' : ' dis'), disabled: !on, onclick: on ? () => ctx.go('import') : null }, icon(ic, 'hb-ic'), h('span', {}, label), icon('plus', 'hb-p'));
  const desc = files.length ? `${files[0].replace(/\.csv$/, '')} 데이터${files.length > 1 ? ` 외 ${files.length - 1}개` : ''}` : '데이터 없음';
  el.append(h('div', { class: 'pg' },
    pageHeader('home', '새로운 작업 만들기', '원하는 AI 작업유형에 따라 아래 버튼을 클릭하세요',
      h('div', { class: 'home-bs' }, btn('fileChart', '테이블 데이터 학습', true), btn('fileText', '텍스트 데이터 학습', false), btn('fileImg', '이미지 데이터 학습', false))),
    h('section', { class: 'card home-ws' },
      h('div', { class: 'card-t' }, h('span', {}, '기존 작업 열기'), h('span', { class: 'sort-t sepd' }, '최종 수정일 기준', icon('chev')), h('span', { class: 'grow' }), h('span', { class: 'grid-b' }, icon('grid'))),
      h('div', { class: 'ws-grid' }, h('div', { class: 'ws-card on', onclick: () => ctx.go('import') },
        h('div', { class: 'ws-h' }, h('span', { class: 'sq' }), h('b', {}, ctx.ws), h('span', { class: 'badge' }, '사용 중')),
        h('div', { class: 'ws-d' }, desc),
        h('div', { class: 'ws-t' }, `생성:${ymd(ctx.startedAt)} / 변경:${ymd(Date.now())}`))))));
}
