// DOM 헬퍼 + AIDU 화면 구성요소(드롭다운·컬럼 목록·슬라이더·카드·표·차트·토스트·모달)
import { appZoom, isDark, onPrefs } from './prefs.js';
// replaceChildren/append에 넘긴 null·false·배열을 h()와 같은 규칙으로 처리 (그대로 두면 "null" 글자가 화면에 찍힘)
for (const m of ['replaceChildren', 'append']) {
  const orig = Element.prototype[m];
  if (!orig.__aidu) {
    const f = function (...k) { return orig.apply(this, k.flat(Infinity).filter(x => x !== null && x !== undefined && x !== false)); };
    f.__aidu = true; Element.prototype[m] = f;
  }
}
export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

/* ---------- 아이콘 (outline, 24 viewBox) ---------- */
const I = {
  home: '<path d="M3.5 10.5 12 3.5l8.5 7V20a1 1 0 0 1-1 1H15v-6H9v6H4.5a1 1 0 0 1-1-1z"/>',
  download: '<path d="M12 3.5v11M7.5 10.5 12 15l4.5-4.5M4 16.5V20h16v-3.5"/>',
  analysis: '<rect x="4" y="3.5" width="16" height="17" rx="2.5"/><path d="M8 8.5h8M8 12h8M8 15.5h5"/>',
  factory: '<path d="M3 20.5V9.5l5 3v-3l5 3v-3l3 0V4h4v16.5z"/><path d="M3 20.5h18M7.5 17h.01M11.5 17h.01M15.5 17h.01"/>',
  train: '<circle cx="5" cy="6" r="2.2"/><circle cx="12" cy="12" r="2.2"/><circle cx="19" cy="6" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><path d="M7 7.2l3.2 3M14 10.2 17 7.2M10.2 13.8 7 16.8M13.8 13.8l3.2 3"/>',
  rocket: '<path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.350 22.350 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0"/><path d="M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5"/>',
  gear: '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/>',
  line: '<path d="M4 4v16h16"/><path d="m7.5 14.5 3.5-4 3 2.5 4.5-5.5"/>',
  candle: '<path d="M8 3.5v17M16 3.5v17"/><rect x="5.5" y="8" width="5" height="6.5" rx="1"/><rect x="13.5" y="10" width="5" height="5.5" rx="1"/>',
  area: '<path d="M4 4v16h16"/><path d="M7 16.5V13l3.5-3 3 2.5 4-4.5v8.5z"/>',
  list: '<path d="M5 4v16h15"/><path d="M9 8.5h8M9 12.5h8M9 16.5h5"/>',
  cpu: '<rect x="5.5" y="5.5" width="13" height="13" rx="2"/><rect x="9" y="9" width="6" height="6" rx=".5"/><path d="M9 2.5v3M15 2.5v3M9 18.5v3M15 18.5v3M2.5 9h3M2.5 15h3M18.5 9h3M18.5 15h3"/>',
  brain: '<path d="M9.5 3.5A3 3 0 0 0 6.5 6.6 3.2 3.2 0 0 0 4 9.8c0 1 .4 1.9 1.1 2.5A3.3 3.3 0 0 0 5.6 17a3.2 3.2 0 0 0 3.9 3.5V3.5z"/><path d="M13 7.5h3.5M13 12h5M13 16.5h3.5M16.5 7.5V5M18 12v-2M16.5 16.5V19"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  table: '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><path d="M3.5 10h17M9.5 4.5v15"/>',
  chev: '<path d="m6 9 6 6 6-6"/>',
  chevL: '<path d="m15 6-6 6 6 6"/>',
  chevR: '<path d="m9 6 6 6-6 6"/>',
  up: '<path d="M12 19V5M6 11l6-6 6 6"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.6h.01"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2.2-2.4 3.6M12 17h.01"/>',
  file: '<path d="M14 3.5H7a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5z"/><path d="M14 3.5v5h5M8.5 13h7M8.5 16.5h5"/>',
  upload: '<path d="M12 15.5V4.5M7.5 9 12 4.5 16.5 9M4 15v4.5h16V15"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M5.5 7l1 13h11l1-13M9 7V4h6v3"/>',
  dl: '<path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14"/>',
  sel: '<rect x="4" y="4" width="16" height="16" rx="1" stroke-dasharray="3 2.5"/>',
  move: '<path d="M12 3v18M3 12h18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"/>',
  zin: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2M8 11h6M11 8v6"/>',
  zout: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2M8 11h6"/>',
  reset: '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4.5V11h-6.5"/>',
  fileChart: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 17v-3M12 17v-6M15 17v-2"/>',
  fileText: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/>',
  fileImg: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><circle cx="10" cy="12" r="1.5"/><path d="m19 17-3-3-7 7"/>',
  fileCheck: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="m9 14 2 2 4-4"/>',
  grid: '<rect x="4" y="4" width="6.5" height="6.5" rx="1"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1"/>',
  sys: '<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6 7 7M17 17l1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4"/><path d="M12 8a4 4 0 0 0 0 8z" fill="currentColor"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>',
  exportBox: '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 12h7M13 9l3 3-3 3"/>',
};
export function icon(name, cls = '') {
  const s = document.createElement('span');
  s.className = 'ic ' + cls;
  s.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${I[name] || ''}</svg>`;
  return s;
}

/* ---------- 숫자 표기 (AIDU 규칙) ---------- */
export const isNullish = v => v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));
// 사사오입 반올림: toFixed·toLocaleString은 이진 값 기준이라 468.825 → 468.82가 된다. 문항의 '반올림'과 맞춘다.
export function roundHU(v, d = 2) {
  if (!Number.isFinite(v)) return v;
  const r = Math.round(Number(Math.abs(v).toPrecision(15) + 'e' + d));
  return Math.sign(v) * Number(r + 'e-' + d);
}
const fx = (v, d = 2) => roundHU(v, d).toFixed(d);
export function nf(v) { // 정수: 천 단위 쉼표, 실수: 소수 둘째 자리
  if (isNullish(v)) return 'NaN';
  if (typeof v !== 'number') return String(v);
  return Number.isInteger(v) ? v.toLocaleString('en-US') : fx(v);
}
// 기초정보 통계값(평균·분위수 등): 정수여도 항상 소수 둘째 자리 (실제 AIDU 실측: min 18.00)
export const f2 = v => (isNullish(v) ? 'NaN' : roundHU(v, 2).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
export const nfSum = v => (isNullish(v) ? 'NaN' : roundHU(v, 2).toLocaleString('en-US', { maximumFractionDigits: 2 }));
export const pct = v => (isNullish(v) ? 'NaN' : `${fx(v)}%`);
export function cell(v, dtype) { // 샘플 보기: float64 컬럼은 정수값이어도 항상 2자리(실측: 44.90, 41.00), int64는 그대로
  if (isNullish(v)) return 'NaN';
  if (typeof v !== 'number') return String(v);
  if (dtype === 'float64') return fx(v);
  return Number.isInteger(v) ? String(v) : fx(v);
}
export const rawv = v => (isNullish(v) ? 'null' : String(v));

/* ---------- 토스트 (우상단) ---------- */
export function toast(msg, kind = 'info') {
  let box = document.getElementById('a-toasts');
  if (!box) { box = h('div', { id: 'a-toasts' }); document.body.append(box); }
  const el = h('div', { class: 'a-toast ' + kind }, icon(kind === 'ok' ? 'check' : 'info', 't-ic'),
    h('div', { class: 't-msg' }, String(msg).split('\n').map((l, i) => (i ? [h('br'), l] : l))),
    h('button', { class: 't-x', onclick: () => el.remove() }, icon('x')));
  box.append(el);
  setTimeout(() => el.classList.add('out'), 3800);
  setTimeout(() => el.remove(), 4200);
}

/* ---------- 모달 ---------- */
export function modal(title, body, buttons, { closeX = false, cls = '' } = {}) {
  const back = h('div', { class: 'a-modal-back' });
  const close = () => back.remove();
  const box = h('div', { class: 'a-modal ' + cls },
    h('div', { class: 'am-t' }, h('span', {}, title), closeX ? h('button', { class: 'am-x', onclick: close }, icon('x')) : null),
    h('div', { class: 'am-b' }, body),
    h('div', { class: 'am-f' }, buttons.map(([lbl, fn, c]) => h('button', {
      class: 'abtn ' + (c || 'line'), onclick: () => { if (fn && fn() === false) return; close(); },
    }, lbl))));
  back.append(box); document.body.append(back);
  return close;
}
export function confirmModal(title, lines, okLabel = '확인') {
  return new Promise(res => modal(title, h('div', {}, [].concat(lines).map(l => h('p', {}, l))), [['취소', () => res(false)], [okLabel, () => res(true), 'primary']]));
}
export function errorModal(msg = '학습 중 오류가 발생했습니다. 설정을 확인한 후 다시 시도해 주세요.', title = '오류') {
  modal(title, h('p', {}, msg), [['확인', null, 'primary']]);
}
export function spinner(text = '처리 중입니다...') {
  const back = h('div', { class: 'a-modal-back light' }, h('div', { class: 'a-spin-box' }, h('div', { class: 'a-spin' }), h('div', {}, text)));
  document.body.append(back);
  return () => back.remove();
}
export const wait = ms => new Promise(r => setTimeout(r, ms));

/* ---------- 버튼 ---------- */
export function btn(lbl, onclick, { kind = 'primary', size = '', disabled = false, cls = '' } = {}) {
  return h('button', { type: 'button', class: `abtn ${kind} ${size} ${cls}`, disabled, onclick }, lbl);
}

/* ---------- 드롭다운 (커스텀) ---------- */
let openDd = null, ddAt = 0, ddW = 0;
function closeDd() { if (openDd) { const f = openDd; openDd = null; f(); } }
document.addEventListener('click', closeDd);
// 휴대폰은 탭 직후에도 관성 스크롤·주소창 접힘(창 높이 변화)이 생긴다 — 열자마자 닫히지 않도록
// 연 직후 잠깐은 스크롤을 무시하고, 창 크기는 '폭'이 바뀔 때만(회전·패널 여닫기) 닫는다
document.addEventListener('scroll', e => { if (Date.now() - ddAt > 400 && !(e.target.closest && e.target.closest('.dd-list'))) closeDd(); }, true);
window.addEventListener('resize', () => { if (window.innerWidth !== ddW) closeDd(); });

// 긴 이름(work_hours_per_week 등)을 '_' 뒤에서 줄바꿈할 수 있게 <wbr>을 끼운다. 글자 내용(textContent)은 그대로.
export function brk(s) {
  const parts = String(s).split('_');
  return parts.flatMap((p, i) => (i < parts.length - 1 ? [p + '_', document.createElement('wbr')] : [p]));
}
export function dropdown(options, value, onChange, { disabled = false, placeholder = '' } = {}) {
  const opts = options.map(o => (Array.isArray(o) ? { v: o[0], l: o[1] ?? o[0], dis: o[2] } : { v: o, l: o }));
  let cur = value;
  const lab = h('span', { class: 'dd-l' });
  const b = h('button', { type: 'button', class: 'dd' + (disabled ? ' dis' : ''), disabled }, lab, icon('chev', 'dd-c'));
  const setLabel = () => {
    const o = opts.find(x => String(x.v) === String(cur));
    lab.replaceChildren(...brk(o ? o.l : placeholder)); b.classList.toggle('ph', !o); b.title = o ? o.l : '';
  };
  setLabel();
  b.addEventListener('click', e => {
    e.stopPropagation();
    if (b.classList.contains('open')) return closeDd();
    closeDd();
    const r = b.getBoundingClientRect();
    const z = appZoom(); // 목록도 AIDU 화면과 같은 배율로 zoom 되므로 화면 좌표를 zoom 으로 나눠 넣는다
    const list = h('div', { class: 'dd-list', style: { left: r.left / z + 'px', top: (r.bottom + 4) / z + 'px', minWidth: r.width / z + 'px' } },
      opts.map(o => h('div', {
        class: 'dd-o' + (String(o.v) === String(cur) ? ' on' : '') + (o.dis ? ' dis' : ''), title: o.l,
        onclick: ev => { ev.stopPropagation(); if (o.dis) return; cur = o.v; setLabel(); closeDd(); if (onChange) onChange(o.v); },
      }, brk(o.l))));
    document.body.append(list);
    const lr = list.getBoundingClientRect();
    if (lr.bottom > window.innerHeight - 8) list.style.top = Math.max(8, r.top - lr.height - 4) / z + 'px';
    if (lr.right > window.innerWidth - 8) list.style.left = Math.max(8, window.innerWidth - lr.width - 8) / z + 'px';
    b.classList.add('open');
    ddAt = Date.now(); ddW = window.innerWidth;
    openDd = () => { list.remove(); b.classList.remove('open'); };
  });
  b.value = () => cur;
  return b;
}

/* ---------- 섹션 라벨 ---------- */
export function label(text, ...right) { return h('div', { class: 'sec-l' }, h('span', {}, text), ...right); }
export function subLabel(text) { return h('div', { class: 'sub-l' }, text); }
export function help(tip) { const s = icon('help', 'help'); if (tip) s.title = tip; return s; }

// 목록·차트 높이 배율 (실제 AIDU 기본 배율 100% 기준 = 1)
export const UI_SCALE = 1;

/* ---------- 컬럼 목록 ---------- */
// mode: 'multi'(체크 원) | 'single'(하나 강조) | 'pick'(배경 강조, 다중)
export function colList({ items, mode = 'single', selected, onChange, footRight, height, extra, empty = '데이터가 없습니다', toggle = false }) {
  const multi = mode === 'multi' || mode === 'pick';
  const sel = multi ? new Set(selected || []) : selected;
  const box = h('div', { class: 'cl-box', style: height ? { maxHeight: Math.round(height * UI_SCALE) + 'px' } : null });
  if (!items.length) box.append(h('div', { class: 'cl-empty' }, empty));
  for (const it of items) {
    const on = multi ? sel.has(it.name) : sel === it.name;
    box.append(h('div', { class: `cl-row ${mode}` + (on ? ' on' : ''), title: it.name, onclick: () => {
      if (multi) { if (sel.has(it.name)) sel.delete(it.name); else sel.add(it.name); onChange([...sel]); }
      else onChange(on && toggle ? null : it.name);
    } },
    mode === 'multi' ? h('span', { class: 'ck' + (on ? ' on' : '') }, on ? icon('check') : null) : null,
    h('span', { class: 'cl-n' }, brk(it.label ?? it.name)),
    it.dtype ? h('span', { class: 'dt' }, it.dtype) : null,
    extra && on ? extra(it) : null));
  }
  return h('div', { class: 'cl' }, box, h('div', { class: 'cl-foot' }, h('span', {}, `총 ${items.length}`), h('span', {}, footRight ?? `최대 ${items.length}`)));
}
export function allToggle(allOn, onClick) {
  return h('button', { type: 'button', class: 'all-t', onclick: onClick }, h('span', { class: 'ck' + (allOn ? ' on' : '') }, allOn ? icon('check') : null), allOn ? '모두 해제' : '모두 선택');
}

/* ---------- 슬라이더 + 숫자 상자 ---------- */
export function slider({ min, max, step = 1, value, onChange, decimals = 0, minLabel, maxLabel }) {
  const fmtL = v => (typeof v === 'string' ? v : Number.isInteger(v) ? v.toLocaleString('en-US') : String(v));
  const rng = h('input', { type: 'range', class: 'rng', min, max, step, value });
  const num = h('input', { type: 'number', class: 'numbox', min, max, step, value });
  const paint = () => { const p = ((Number(rng.value) - min) / (max - min || 1)) * 100; rng.style.setProperty('--p', p + '%'); };
  const out = v => (decimals ? Number(Number(v).toFixed(decimals)) : Math.round(Number(v)));
  rng.addEventListener('input', () => { num.value = out(rng.value); paint(); if (onChange) onChange(out(rng.value)); });
  num.addEventListener('change', () => {
    let v = Number(num.value); if (!Number.isFinite(v)) v = Number(rng.value);
    v = Math.min(max, Math.max(min, v)); num.value = out(v); rng.value = v; paint(); if (onChange) onChange(out(v));
  });
  paint();
  return h('div', { class: 'sld' }, h('div', { class: 'sld-l' }, h('span', {}, fmtL(minLabel ?? min)), h('span', {}, fmtL(maxLabel ?? max))), rng, h('div', { class: 'sld-n' }, num));
}

/* ---------- 페이지/카드 ---------- */
export function pageHeader(ic, title, sub, ...extra) {
  return h('div', { class: 'pg-head card' }, h('div', { class: 'ph-ic' }, icon(ic)), h('div', { class: 'ph-tx' }, h('div', { class: 'ph-t' }, title), h('div', { class: 'ph-s' }, sub), ...extra));
}
export function chip(text, ic = 'table') { return h('span', { class: 'chip' }, ic ? icon(ic) : null, text); }
export function emptyState(text) { return h('div', { class: 'empty-st' }, text); }

// wide: 컬럼 목록이 든 2단 설정. 넓은 화면에선 컬럼 이름이 실제 AIDU처럼 11~13자 보이도록 넓게 두고,
// 좁은 화면에선 예전 최소폭(277px, 385px 카드 기준)까지 줄어들어 결과 영역을 예전만큼 남긴다.
// min: 최소폭을 직접 줄 때, cols: 칸 비율(grid-template-columns)을 직접 줄 때
export function settingsCard(title, columns, { width, wide = false, min, cols } = {}) {
  const minW = min ?? (wide ? 277 : Math.round(width * 0.72));
  const card = h('section', { class: 'card set-card' + (wide ? ' wide' : ''), style: width ? { width: width + 'px', flexBasis: width + 'px', minWidth: minW + 'px' } : null });
  const fold = h('button', { type: 'button', class: 'fold', title: '접기', onclick: () => {
    card.classList.toggle('folded');
    fold.replaceChildren(icon(card.classList.contains('folded') ? 'chevR' : 'chevL'));
    setTimeout(() => window.dispatchEvent(new Event('resize')), 50);
  } }, icon('chevL'));
  card.append(h('div', { class: 'card-t' }, h('span', {}, title)), fold,
    h('div', { class: 'set-cols', style: { gridTemplateColumns: cols ?? `repeat(${columns.length}, minmax(0, 1fr))` } }, columns.map(c => h('div', { class: 'set-col' }, c))));
  return card;
}
// 설정 카드의 버튼(분석하기·학습 시작 등)을 누른 시각. 결과 카드를 그 결과로 채울 때만 결과 쪽으로 스크롤한다.
let lastAct = 0;
document.addEventListener('click', e => { if (e.target.closest && e.target.closest('.set-card button, .set-card .abtn')) lastAct = Date.now(); }, true);
// 본문이 좁아 카드가 위아래로 쌓였을 때(문제 패널을 연 1280~1366 화면 등) 결과가 설정 카드 아래 화면 밖에 생기면
// 결과가 나온 줄도 모르게 된다 → 결과 카드 윗부분이 보이도록 본문을 스크롤한다.
function revealResult(el) {
  if (!lastAct || Date.now() - lastAct > 60000) return;
  const main = el.closest('.a-main');
  if (!main) return;
  const mr = main.getBoundingClientRect(), r = el.getBoundingClientRect();
  lastAct = 0;
  if (r.top < mr.bottom - 120) return; // 이미 화면에 보이면 그대로
  main.scrollTo({ top: main.scrollTop + (r.top - mr.top - 8) / appZoom(), behavior: 'smooth' }); // 화면 좌표 → 본문(zoom 된) 좌표
}
export function resultCard(title) {
  const chipBox = h('span', { class: 'rc-chip' });
  const act = h('span', { class: 'rc-act' });
  const body = h('div', { class: 'rc-body' });
  const el = h('section', { class: 'card res-card' }, h('div', { class: 'card-t' }, h('span', {}, title), chipBox, act), body);
  new MutationObserver(() => {
    if (body.firstElementChild && !body.firstElementChild.classList.contains('empty-st')) requestAnimationFrame(() => revealResult(el));
  }).observe(body, { childList: true });
  return {
    el, body,
    chip(text, ic) { chipBox.replaceChildren(...(text ? [chip(text, ic)] : [])); },
    actions(...b) { act.replaceChildren(...b); },
  };
}
export function divider() { return h('div', { class: 'hr' }); }
export function sectionChip(text) { return h('div', { class: 'sec-chip' }, h('span', {}, text)); }

/* ---------- 표 카드 ---------- */
export function tcard(title, cols, rows, { cls = '', maxH } = {}) {
  const C = cols.map(c => (typeof c === 'string' ? { t: c } : c));
  const tbl = h('table', { class: 'atbl' },
    h('thead', {}, h('tr', {}, C.map(c => h('th', { class: c.align || '' }, c.t)))),
    h('tbody', {}, rows.map(r => (r instanceof Node ? r : h('tr', {}, r.map((v, i) => h('td', { class: (C[i] && C[i].align) || '', title: typeof v === 'string' ? v : null }, v)))))));
  return h('div', { class: 'tcard ' + cls }, title ? h('div', { class: 'tc-t' }, title) : null, h('div', { class: 'tc-b', style: maxH ? { maxHeight: maxH + 'px' } : null }, tbl));
}

/* ---------- 페이지 넘김 ---------- */
export function pager(total, size, page, onPage) {
  const pages = Math.max(1, Math.ceil(total / size));
  const nums = [];
  const add = p => nums.push(h('button', { type: 'button', class: 'pg-n' + (p === page ? ' on' : ''), onclick: () => onPage(p) }, p));
  if (pages <= 7) for (let p = 1; p <= pages; p++) add(p);
  else {
    const set = new Set([1, page - 1, page, page + 1, pages].filter(p => p >= 1 && p <= pages));
    let prev = 0;
    for (const p of [...set].sort((a, b) => a - b)) { if (p - prev > 1) nums.push(h('span', { class: 'pg-dots' }, '...')); add(p); prev = p; }
  }
  // 실제 AIDU: [페이지 입력][이동] « ‹ 1 2 … 100 › »
  const jump = h('input', { type: 'number', class: 'pg-in', min: 1, max: pages, onkeydown: e => { if (e.key === 'Enter') go(); } });
  const go = () => { const p = Math.round(Number(jump.value)); if (p >= 1 && p <= pages) onPage(p); };
  const arrow = (ic, dis, p) => h('button', { type: 'button', class: 'pg-n arrow', disabled: dis, onclick: () => onPage(p) }, ic);
  return h('div', { class: 'pager' },
    jump, h('button', { type: 'button', class: 'pg-go', onclick: go }, '이동'),
    arrow('«', page <= 1, 1), arrow('‹', page <= 1, page - 1),
    nums,
    arrow('›', page >= pages, page + 1), arrow('»', page >= pages, pages));
}

/* ---------- 차트 ---------- */
export const COLORS = ['#636efa', '#EF553B', '#00cc96', '#ab63fa', '#FFA15A', '#19d3f3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52'];
export function plot(el, traces, layout = {}) {
  const P = window.Plotly;
  if (!P) { el.textContent = '차트 라이브러리를 불러오지 못했습니다. 인터넷 연결을 확인하세요.'; return; }
  const C = plotColors();
  const ax = { gridcolor: C.grid, zerolinecolor: C.grid, linecolor: C.grid, automargin: true };
  const L = { margin: { l: 50, r: 20, t: 20, b: 45 }, font: { family: 'Pretendard, "Malgun Gothic", sans-serif', size: 11, color: C.fg }, paper_bgcolor: C.bg, plot_bgcolor: C.bg, xaxis: {}, yaxis: {}, ...layout };
  L.legend = { bordercolor: C.legend, borderwidth: 1, ...(layout.legend || {}) }; // AIDU 범례는 얇은 회색 테두리 상자
  for (const k of Object.keys(L)) if (/^[xy]axis\d*$/.test(k)) L[k] = { ...ax, ...L[k] };
  const fail = e => { console.warn(e); el.textContent = '이 데이터로는 차트를 그릴 수 없습니다.'; };
  try { const r = P.newPlot(el, traces, L, { responsive: true, displaylogo: false, displayModeBar: false }); if (r && r.catch) r.catch(fail); } catch (e) { fail(e); }
}
// 화면 모드(라이트/다크)에 따른 차트 색. 다크는 실제 AIDU 다크 모드 화면에서 잰 색(카드 #35414f, 밝은 글자, 옅은 격자)
function plotColors() {
  return isDark() ? { fg: '#d5dbe3', grid: '#4a5563', bg: '#35414f', legend: '#5a6573' } : { fg: '#444', grid: '#ebedf0', bg: '#fff', legend: '#d0d3d9' };
}
// 화면 모드를 바꾸면 이미 그려진 차트도 색만 바꿔 다시 칠한다(격자를 일부러 숨긴 히트맵 축은 그대로)
let plotDark = isDark();
onPrefs(() => {
  const dk = isDark(); if (dk === plotDark) return; plotDark = dk;
  const P = window.Plotly; if (!P) return;
  const C = plotColors();
  document.querySelectorAll('.js-plotly-plot').forEach(el => {
    const upd = { paper_bgcolor: C.bg, plot_bgcolor: C.bg, 'font.color': C.fg, 'legend.bordercolor': C.legend };
    for (const a of axesOf(el)) {
      const g = el.layout && el.layout[a] && el.layout[a].gridcolor;
      if (g === 'rgba(0,0,0,0)') continue;
      upd[a + '.gridcolor'] = C.grid; upd[a + '.zerolinecolor'] = C.grid; upd[a + '.linecolor'] = C.grid;
    }
    try { P.relayout(el, upd); } catch { /* noop */ }
  });
});
function axesOf(el) { return Object.keys(el._fullLayout || {}).filter(k => /^[xy]axis\d*$/.test(k)); }
export function chartCard(title, { height = 300, cls = '' } = {}) {
  const plotEl = h('div', { class: 'cc-plot', style: { height: Math.round(height * UI_SCALE) + 'px' } });
  const P = () => window.Plotly;
  const zoom = f => {
    if (!P() || !plotEl._fullLayout) return;
    const upd = {};
    for (const a of axesOf(plotEl)) {
      const r = plotEl._fullLayout[a].range; if (!r || typeof r[0] !== 'number') continue;
      const c = (r[0] + r[1]) / 2, w = ((r[1] - r[0]) / 2) * f; upd[a + '.range'] = [c - w, c + w];
    }
    P().relayout(plotEl, upd);
  };
  const mb = (ic, tip, fn) => h('button', { type: 'button', class: 'mb', title: tip, onclick: fn }, icon(ic));
  const el = h('div', { class: 'ccard ' + cls },
    h('div', { class: 'cc-t' }, h('span', {}, title), h('span', { class: 'mbar' },
      mb('dl', 'Download plot as a png', () => P() && P().downloadImage(plotEl, { format: 'png', filename: title.replace(/\s+/g, '_') })),
      mb('sel', 'Box Select', () => P() && P().relayout(plotEl, { dragmode: 'select' })),
      mb('move', 'Pan', () => P() && P().relayout(plotEl, { dragmode: 'pan' })),
      mb('zin', 'Zoom in', () => zoom(0.5)),
      mb('zout', 'Zoom out', () => zoom(2)),
      mb('reset', 'Reset axes', () => { if (!P()) return; const u = { dragmode: 'zoom' }; axesOf(plotEl).forEach(a => { u[a + '.autorange'] = true; }); P().relayout(plotEl, u); }))),
    plotEl);
  return { el, plotEl, draw: (t, l) => requestAnimationFrame(() => plot(plotEl, t, { height, ...l })) };
}
export function sliceDs(ds, n) {
  if (n >= ds.rows) return ds;
  const data = {};
  for (const c of ds.columns) data[c.name] = ds.data[c.name].slice(0, n);
  return { ...ds, data, rows: n };
}
export const colItems = ds => ds.columns.map(c => ({ name: c.name, dtype: c.dtype }));
