// AIDU 화면 골격: 상단 파란 바 + 왼쪽 아이콘 레일(마우스를 올리면 펼침) + 본문
import { h, icon, confirmModal, toast } from './ui.js';
import { keepScroll } from './keepscroll.js';
import * as home from './pages/home.js';
import * as imp from './pages/import.js';
import * as basicinfo from './pages/basicinfo.js';
import * as viz from './pages/viz.js';
import * as unsup from './pages/unsup.js';
import * as sample from './pages/sample.js';
import * as process from './pages/process.js';
import * as ml from './pages/ml.js';
import * as dl from './pages/dl.js';
import * as use from './pages/use.js';
import { openSettings } from './pages/settings.js';
import { apply as applyPrefs, onPrefs } from './prefs.js';
import { initI18n, isEn, RAIL_EN } from './i18n.js';

const MENU = [
  { id: 'home', label: '홈', icon: 'home', page: home },
  { id: 'import', label: '데이터 가져오기', icon: 'download', page: imp },
  { group: 'analysis', label: '데이터 분석', icon: 'analysis', items: [
    { id: 'basicinfo', label: '기초정보분석', icon: 'line', page: basicinfo },
    { id: 'viz', label: '시각화분석', icon: 'candle', page: viz },
    { id: 'unsup', label: '비지도학습분석', icon: 'area', page: unsup },
    { id: 'sample', label: '데이터샘플보기', icon: 'list', page: sample },
  ] },
  { id: 'process', label: '데이터 가공', icon: 'factory', page: process },
  { group: 'train', label: 'AI 모델 학습', icon: 'train', items: [
    { id: 'ml', label: '머신러닝 학습', icon: 'cpu', page: ml },
    { id: 'dl', label: '딥러닝 학습', icon: 'brain', page: dl },
  ] },
  { id: 'use', label: 'AI 모델 활용', icon: 'rocket', page: use },
];

export function mountShell(root, ctx) {
  const pages = {};
  const open = new Set();
  const content = h('main', { class: 'a-main' });
  const forgetScroll = keepScroll(content);
  const rail = h('nav', { class: 'a-rail' });
  const slot = h('div', { class: 'a-slot' });
  const top = h('header', { class: 'a-top' },
    h('b', { class: 'a-logo' }, 'AIDU'),
    h('button', { type: 'button', class: 'a-tbtn', onclick: () => go(ctx.state.page, true) }, '새로고침'),
    h('button', { type: 'button', class: 'a-tbtn', onclick: resetData }, '데이터 초기화'),
    h('div', { class: 'grow' }),
    h('div', { class: 'a-ws' }, h('span', {}, '현재 작업공간:'), h('b', {}, ctx.ws)),
    h('span', { class: 'a-dot' }),
    slot);
  for (const m of MENU) { if (m.page) pages[m.id] = m.page; (m.items || []).forEach(it => { pages[it.id] = it.page; }); }

  function drawRail() {
    const cur = ctx.state.page;
    const lbl = it => (isEn() && RAIL_EN[it.id || it.group]) || it.label;
    const item = (it, sub) => h('button', { type: 'button', class: 'r-i' + (sub ? ' sub' : '') + (cur === it.id ? ' on' : ''), title: lbl(it), onclick: it.onclick || (() => go(it.id)) },
      icon(it.icon), h('span', { class: 'r-l' }, lbl(it)));
    const kids = [];
    for (const m of MENU) {
      if (!m.group) { kids.push(item(m)); continue; }
      const active = m.items.some(it => it.id === cur);
      const isOpen = open.has(m.group) || active;
      kids.push(h('button', { type: 'button', class: 'r-i grp' + (active ? ' on' : '') + (isOpen ? ' open' : ''), title: lbl(m), onclick: () => {
        if (!rail.classList.contains('x')) { go(m.items[0].id); return; } // 접힌 채로 눌리면(키보드 등) 첫 하위 메뉴로
        if (open.has(m.group)) open.delete(m.group); else open.add(m.group); drawRail();
      } }, icon(m.icon), h('span', { class: 'r-l' }, lbl(m)), icon('chev', 'r-chev')));
      if (isOpen) kids.push(h('div', { class: 'r-subs' }, m.items.map(it => item(it, true))));
    }
    rail.replaceChildren(h('div', { class: 'r-top' }, kids), h('div', { class: 'r-bot' }, item({ id: 'settings', label: '설정', icon: 'gear', onclick: () => { rail.blur(); if (byTouch) collapse(); openSettings(); } })));
  }
  // 레일 펼침(.x): 마우스는 올리면 펼치고 벗어나면 접는다(실제 AIDU와 같음).
  // 터치에는 '올리기'가 없으므로 — 접힌 레일을 처음 탭하면 펼치기만 하고(이동 X), 펼친 뒤에는 데스크톱과 똑같이
  // 그룹을 탭하면 하위 메뉴 접기/펼치기, 항목을 탭하면 이동 후 레일을 접는다. 레일 밖을 탭하면 접기만 한다.
  let byTouch = false, lastPtr = 'mouse', swallowUntil = 0;
  function collapse() { rail.classList.remove('x'); byTouch = false; open.clear(); drawRail(); }
  rail.addEventListener('pointerenter', e => { if (e.pointerType !== 'touch') rail.classList.add('x'); });
  rail.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch' && !byTouch) collapse(); });
  document.addEventListener('pointerdown', e => {
    lastPtr = e.pointerType;
    if (byTouch && !rail.contains(e.target)) { collapse(); swallowUntil = Date.now() + 700; } // 바깥 탭은 접기만(뒤 버튼이 눌리지 않게)
  }, true);
  document.addEventListener('click', e => { if (Date.now() < swallowUntil && !rail.contains(e.target)) { swallowUntil = 0; e.stopPropagation(); e.preventDefault(); } }, true);
  rail.addEventListener('click', e => {
    if (lastPtr !== 'touch' || rail.classList.contains('x')) return;
    e.stopPropagation(); e.preventDefault(); rail.classList.add('x'); byTouch = true;
  }, true);
  // 설정(화면 모드·언어·글자 크기·배율): 저장된 값을 바로 적용하고, 바뀌면 레일 글자를 다시 그린다
  applyPrefs();
  initI18n();
  onPrefs(() => drawRail());

  root.replaceChildren(h('div', { class: 'aidu' }, top, h('div', { class: 'a-body' }, rail, content)));

  async function resetData() {
    if (!(await confirmModal('데이터 초기화', ['작업공간의 가져온 데이터, 가공 데이터, 저장 모델이 모두 삭제됩니다.', '초기화하시겠습니까?']))) return;
    ctx.store.clear(); ctx.state = { page: 'home' }; toast('데이터가 초기화되었습니다.', 'ok'); go('home', true);
  }

  let cleanup = null;
  async function go(id, force = false) {
    if (!force && ctx.state.leaveGuard && ctx.state.page !== id && !(await ctx.state.leaveGuard())) return;
    ctx.state.leaveGuard = null;
    if (cleanup) { try { cleanup(); } catch { /* noop */ } cleanup = null; }
    ctx.state.page = id;
    if (byTouch) { rail.classList.remove('x'); byTouch = false; open.clear(); }
    drawRail();
    forgetScroll();
    content.replaceChildren();
    content.scrollTop = 0;
    rail.blur();
    try {
      const r = pages[id].render(content, ctx);
      if (typeof r === 'function') cleanup = r;
    } catch (e) { console.warn(e); rescue(id); }
  }
  // 안전망: 화면을 그리다 예상하지 못한 오류가 나도 빈 화면 대신 돌아갈 길을 보여 준다. 답안·시간·저장한 데이터는 건드리지 않는다.
  function rescue(id) {
    ctx.state.leaveGuard = null;
    const again = keep => { const keepName = ctx.state.dataset; ctx.state = { page: id, dataset: keep ? keepName : ctx.meta.file }; if (!keep) ctx.store.importFile(ctx.meta.file); go(id, true); };
    content.replaceChildren(h('div', { class: 'pg' }, h('section', { class: 'card', style: { padding: '26px' } },
      h('div', { class: 'empty-st' }, h('p', {}, '이 화면을 그리지 못했습니다. 입력한 답안과 남은 시간은 그대로 있습니다.'),
        h('div', { style: { display: 'flex', gap: '10px', justifyContent: 'center', marginTop: '14px', flexWrap: 'wrap' } },
          h('button', { type: 'button', class: 'abtn primary', onclick: () => again(true) }, '이 화면 다시 열기'),
          h('button', { type: 'button', class: 'abtn line', onclick: () => again(false) }, '원본 데이터로 계속하기'))))));
  }
  // 버튼을 누른 뒤에 난 오류: 남아 있는 기다림 창을 치우고, 화면이 비었으면 복구 화면을, 아니면 짧은 안내를 보여 준다
  let lastErr = 0;
  const onErr = e => {
    const err = e.reason || e.error; if (!err || !/assets\/js\//.test(String(err.stack || ''))) return; // 확장 프로그램·차트 크기 알림 등은 무시
    document.querySelectorAll('.a-modal-back.light').forEach(x => x.remove());
    if (!content.innerText.trim()) return rescue(ctx.state.page);
    if (Date.now() - lastErr > 3000) toast('방금 한 조작을 처리하지 못했습니다. 화면이 이상하면 위쪽 [새로고침]을 눌러 주세요. 답안과 시간은 그대로 있습니다.');
    lastErr = Date.now();
  };
  window.addEventListener('error', onErr); window.addEventListener('unhandledrejection', onErr);
  ctx.go = go;
  ctx.slot = slot;
  go('home');
}
