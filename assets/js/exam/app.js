// 시험 화면: 입장 확인 → 데이터 로드 → AIDU 시뮬레이터 + 오른쪽 문제 패널 + 60분 타이머 → 제출·채점 → 결과표 / 해설 모드
import { createStore } from '../sim/store.js';
import { mountShell } from '../sim/shell.js';
import { h, modal, toast } from '../sim/ui.js';
import { score, gradeAnswer, timeLeft, fmtClock, DURATION_MS } from '../core/grade.js';
import { mountSheet, areaOf, blank, choiceText, answerText, escapeHtml } from './sheet.js';

const ENTRY_KEY = 'aicebasicx.entry';
// 회차 목록은 회차를 새 탭으로 연다. 새 탭에는 sessionStorage가 넘어오지 않으므로,
// 회차 목록이 링크를 누를 때 남긴 입장 표시(2분 유효)를 이어받는다.
const PASS_KEY = 'aicebasicx.entryPass';
try {
  const at = Number(localStorage.getItem(PASS_KEY));
  if (sessionStorage.getItem(ENTRY_KEY) !== 'ok' && at && Date.now() - at < 2 * 60 * 1000) sessionStorage.setItem(ENTRY_KEY, 'ok');
} catch { /* 저장소 차단 */ }
if (sessionStorage.getItem(ENTRY_KEY) !== 'ok') location.replace('index.html');

const params = new URLSearchParams(location.search);
const round = Number(params.get('r')) || 1;
const STUDY = params.get('mode') === 'study';
// 해설 모드는 실전 기록(답안·시간·AIDU 작업)과 따로 저장한다
const NS = STUDY ? `aicebasicx.s${round}` : `aicebasicx.r${round}`;
const K = k => `${NS}.${k}`;
// 저장 공간이 없거나 막혀 있으면 이 탭의 임시 저장소(sessionStorage)에 두고 계속 진행한다
const read = (s, k) => { try { return JSON.parse(s().getItem(K(k))); } catch { return null; } };
const get = k => read(() => sessionStorage, k) ?? read(() => localStorage, k);
const obj = v => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});
let putWarned = false;
function warnStore() {
  if (putWarned) return; putWarned = true;
  toast('이 브라우저에 저장할 공간이 부족합니다. 시험은 계속할 수 있지만, 이 탭을 닫지 마세요.');
}
function put(k, v) {
  const s = JSON.stringify(v);
  try { localStorage.setItem(K(k), s); } catch { try { sessionStorage.setItem(K(k), s); } catch { /* 둘 다 막힘 */ } warnStore(); return; }
  try { sessionStorage.removeItem(K(k)); } catch { /* 저장소 차단 */ }
}

async function load(path, json = true) {
  const r = await fetch(`rounds/round${round}/${path}`, { cache: 'no-cache' });
  if (!r.ok) throw new Error(path);
  return json ? r.json() : r.text();
}
const $ = id => document.getElementById(id);

let qdSetOpen = null;
function setupDrawer() {
  const qd = $('qd');
  qdSetOpen = o => { qd.classList.toggle('open', o); document.documentElement.classList.toggle('qd-on', o); qd.querySelector('.arr').textContent = o ? '▶' : '◀'; sessionStorage.setItem('aicebasicx.qd', o ? '1' : '0'); setTimeout(() => window.dispatchEvent(new Event('resize')), 260); };
  qdSetOpen(sessionStorage.getItem('aicebasicx.qd') !== '0');
  let noClickUntil = 0; // 끌기를 마친 손가락이 떼질 때 생기는 클릭은 무시(끌어서 연 패널이 바로 닫히지 않게)
  $('qd-tab').onclick = () => { if (Date.now() < noClickUntil) return; qdSetOpen(!qd.classList.contains('open')); };
  $('qd-close').onclick = () => qdSetOpen(false);
  const dim = $('qd-dim');
  dim.onclick = () => { if (Date.now() < noClickUntil) return; qdSetOpen(false); };
  setupSwipe(qd, dim, () => { noClickUntil = Date.now() + 400; });
}
/* 손가락으로 문제 패널 여닫기(터치 화면):
   - 닫혀 있을 때: 오른쪽 가장자리의 [문제] 탭을 잡고 왼쪽으로 끌면 손가락을 따라 펼쳐진다
   - 열려 있을 때: 패널(또는 왼쪽에 남은 어두운 부분)을 오른쪽으로 밀면 따라 닫힌다
   - 손을 뗄 때 30% 넘게 끌었거나 빠르게 튕기면 끝까지 열리고/닫히고, 아니면 원래대로 돌아간다
   - 세로로 움직이면 끌기가 아니라 평소 스크롤 */
function setupSwipe(qd, dim, onDragEnd) {
  let g = null;
  const begin = (e, fromTab) => {
    if (e.touches.length !== 1) { g = null; return; }
    const open = qd.classList.contains('open');
    if (!open && !fromTab) { g = null; return; }
    const t = e.touches[0];
    g = { x: t.clientX, y: t.clientY, open, w: qd.getBoundingClientRect().width, drag: false, dx: 0, hist: [] };
  };
  const move = e => {
    if (!g) return;
    const t = e.touches[0], mx = t.clientX - g.x, my = t.clientY - g.y;
    if (!g.drag) {
      if (Math.abs(mx) < 8 && Math.abs(my) < 8) return;
      if (Math.abs(mx) <= Math.abs(my)) { g = null; return; } // 세로 → 스크롤에 양보
      g.drag = true; qd.classList.add('drag'); dim.classList.add('drag');
    }
    e.preventDefault();
    g.dx = mx;
    const now = Date.now(); g.hist.push([now, mx]); while (g.hist.length > 2 && now - g.hist[0][0] > 100) g.hist.shift(); // 최근 0.1초 움직임(튕기기 속도용)
    const off = Math.max(0, Math.min(g.w, (g.open ? 0 : g.w) + mx)); // 0 = 다 열림, w = 다 닫힘
    qd.style.transform = `translateX(${off}px)`;
    dim.style.opacity = String(1 - off / g.w);
    dim.style.visibility = 'visible';
  };
  const end = () => {
    if (!g) return;
    const st = g; g = null;
    if (!st.drag) return;
    const h0 = st.hist[0] || [Date.now(), 0];
    const v = (st.dx - h0[1]) / Math.max(16, Date.now() - h0[0]); // 마지막 순간의 속도 px/ms, 음수 = 왼쪽
    const open = st.open ? !(st.dx > st.w * 0.3 || (v > 0.4 && st.dx > 30)) : (-st.dx > st.w * 0.3 || (v < -0.4 && st.dx < -30));
    qd.classList.remove('drag'); dim.classList.remove('drag');
    qd.style.transform = ''; dim.style.opacity = ''; dim.style.visibility = '';
    onDragEnd();
    qdSetOpen(open);
  };
  const tab = $('qd-tab');
  tab.addEventListener('touchstart', e => { begin(e, true); e.stopPropagation(); }, { passive: true });
  qd.addEventListener('touchstart', e => begin(e, false), { passive: true });
  dim.addEventListener('touchstart', e => begin(e, false), { passive: true });
  for (const el of [qd, dim]) {
    el.addEventListener('touchmove', move, { passive: false });
    el.addEventListener('touchend', end);
    el.addEventListener('touchcancel', end);
  }
}
let train = null; // 문항의 학습 설정(train.json): 직접 학습할 때 같은 방식의 모델을 쓰는 데 필요하다
function mountAidu(meta, csv, ml, dl, startedAt) {
  const d = new Date(startedAt), p2 = n => String(n).padStart(2, '0');
  const ws = `New_Workspace_${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}_${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`;
  const store = createStore(round, meta, csv, NS, warnStore);
  const ctx = { store, meta, ml, dl, train, knn: ml.knn, round, ws, startedAt, state: {} };
  mountShell($('aidu-root'), ctx);
  return ctx;
}

async function main() {
  const [meta, qs, csv, ml, dl] = await Promise.all([load('meta.json'), load('questions.json'), load('data.csv', false), load('ml.json'), load('dl.json')]);
  train = await load('train.json').catch(() => null);
  ml.knn = meta.knn ? await load('knn.json') : null; // 이웃 수를 바꿔 보는 문항이 있는 회차만
  const label = meta.label || `${round}회`;
  document.title = `AICE BASIC ${STUDY ? '해설 모드' : '모의고사'} · ${label}`;
  const questions = qs.questions;
  let answers = obj(get('answers'));
  let flags = obj(get('flags'));
  let startedAt = get('startedAt');
  if (!Number.isFinite(startedAt) || startedAt <= 0) { startedAt = Date.now(); put('startedAt', startedAt); }
  $('round-t').textContent = `${label} · ${meta.title}`;

  if (STUDY) return studyMode(meta, questions, csv, ml, dl, startedAt);
  if (get('submitted')) {
    const mode = new URLSearchParams(location.search).get('view');
    if (mode === 'review') return reviewMode(meta, questions, answers, csv, ml, dl, startedAt);
    return showResult(meta, questions, answers);
  }

  setupDrawer();
  const ctx = mountAidu(meta, csv, ml, dl, startedAt);
  const slotTimer = h('b', {}, '60:00');
  const slotBox = h('span', { class: 'a-timer' }, '남은 시간', slotTimer);
  ctx.slot.append(slotBox, h('button', { type: 'button', class: 'a-qbtn', onclick: () => qdSetOpen(!$('qd').classList.contains('open')) }, '문제'));

  const cnt = $('qd-cnt');
  const answered = () => questions.filter(q => !blank(answers[q.id])).length;
  const setCnt = () => { cnt.textContent = `${answered()}/${questions.length}`; };
  mountSheet($('sheet'), {
    meta, questions, answers, flags, review: null,
    onAnswer: (id, v) => { answers[id] = v; put('answers', answers); setCnt(); },
    onFlag: (id, on) => { if (on) flags[id] = true; else delete flags[id]; put('flags', flags); },
  });
  setCnt();

  const timerEl = $('timer');
  let tick;
  const submit = () => { put('submitted', true); clearInterval(tick); location.replace(`exam.html?r=${round}`); };
  $('submit').onclick = () => {
    const left = questions.length - answered();
    const fl = Object.keys(flags).length;
    modal('답안 제출', h('div', {},
      h('p', {}, `답한 문항 ${answered()} / ${questions.length}`),
      left ? h('p', { class: 'warn-t' }, `답하지 않은 문항이 ${left}개 있습니다.`) : null,
      fl ? h('p', { class: 'warn-t' }, `'다시 볼 문제'로 표시한 문항이 ${fl}개 있습니다.`) : null,
      h('p', {}, '제출하면 답안을 수정할 수 없습니다. 제출하시겠습니까?')),
    [['취소'], ['제출', submit, 'primary']]);
  };
  const tickFn = () => {
    const left = timeLeft(startedAt, Date.now(), DURATION_MS);
    const t = fmtClock(left), warn = left <= 10 * 60 * 1000;
    timerEl.textContent = t; slotTimer.textContent = t;
    $('qd-timer').classList.toggle('warn', warn); slotBox.classList.toggle('warn', warn);
    if (left <= 0) { clearInterval(tick); put('submitted', true); modal('시험 종료', h('p', {}, '시험 시간이 끝나 답안이 자동 제출되었습니다.'), [['결과 보기', () => location.replace(`exam.html?r=${round}`), 'primary']]); }
  };
  tick = setInterval(tickFn, 1000);
  tickFn();
}

// 해설 모드(공부용): 제출 없이 처음부터 문항마다 정답·해설·AIDU 풀이 순서를 보며 푼다. 시간 제한 없음.
function studyMode(meta, questions, csv, ml, dl, startedAt) {
  document.body.classList.add('review-mode', 'study-mode');
  setupDrawer();
  qdSetOpen(true);
  const ctx = mountAidu(meta, csv, ml, dl, startedAt);
  const answers = obj(get('answers'));
  const study = { show: get('showExp') ?? true, grade: gradeAnswer };
  const cnt = $('qd-cnt');
  const okN = () => questions.filter(q => gradeAnswer(q, answers[q.id])).length;
  const doneN = () => questions.filter(q => !blank(answers[q.id])).length;
  // 해설을 가렸을 때는 맞힌 수도 숨기고 답한 수만 보여 준다
  const setCnt = () => {
    const [k, n] = study.show ? ['맞힌 문항', okN()] : ['답한 문항', doneN()];
    cnt.textContent = `${n}/${questions.length}`;
    $('qd-timer').replaceChildren(h('span', {}, k), h('b', {}, `${n} / ${questions.length}`));
  };
  ctx.slot.append(h('span', { class: 'a-timer' }, '해설 모드', h('b', {}, '시간 제한 없음')),
    h('button', { type: 'button', class: 'a-qbtn', onclick: () => qdSetOpen(!$('qd').classList.contains('open')) }, '문제'));
  $('qd').querySelector('.qd-tab .v').textContent = '해설';
  $('qd').querySelector('.qd-title b').textContent = 'AICE BASIC 해설 모드';
  const sheet = mountSheet($('sheet'), {
    meta, questions, answers, flags: {}, review: null, study,
    onAnswer: (id, v) => { answers[id] = v; put('answers', answers); setCnt(); }, onFlag() {},
  });
  const sb = $('submit');
  const label = () => { sb.textContent = study.show ? '해설 숨기기' : '해설 보기'; sb.title = study.show ? '먼저 풀어 보고 싶을 때 해설을 가립니다' : '정답·해설·풀이 순서를 펼칩니다'; };
  sb.onclick = () => { study.show = !study.show; put('showExp', study.show); label(); setCnt(); sheet.redraw(); };
  label();
  setCnt();
}

// 해설 보기(제출 후): AIDU는 그대로 쓸 수 있고, 오른쪽 패널에 내 답·정답·해설이 나온다
function reviewMode(meta, questions, answers, csv, ml, dl, startedAt) {
  document.body.classList.add('review-mode');
  setupDrawer();
  qdSetOpen(true);
  const ctx = mountAidu(meta, csv, ml, dl, startedAt);
  const r = score(questions, answers);
  ctx.slot.append(h('span', { class: 'a-timer' }, '해설 보기', h('b', {}, `${r.total}점`)),
    h('button', { type: 'button', class: 'a-qbtn', onclick: () => qdSetOpen(!$('qd').classList.contains('open')) }, '해설'));
  $('qd-timer').replaceChildren(h('span', {}, '점수'), h('b', {}, `${r.total} / ${r.max}`));
  const sb = $('submit'); sb.textContent = '결과표'; sb.onclick = () => location.replace(`exam.html?r=${round}`);
  $('qd-cnt').textContent = `${r.per.filter(p => p.ok).length}/${questions.length}`;
  $('qd').querySelector('.qd-tab .v').textContent = '해설';
  const sheet = mountSheet($('sheet'), { meta, questions, answers, flags: {}, review: r.per, onAnswer() {}, onFlag() {} });
  const at = Number(new URLSearchParams(location.search).get('q'));
  if (at) sheet.go(at - 1);
}

function showResult(meta, questions, answers) {
  const r = score(questions, answers);
  put('score', r.total);
  document.body.classList.add('result-mode');
  document.documentElement.classList.remove('exam');
  const pct = Math.round((r.total / r.max) * 100);
  const mine = q => (blank(answers[q.id]) ? '<i class="muted">무응답</i>' : q.type === 'choice' ? choiceText(q, Number(answers[q.id])) : escapeHtml(String(answers[q.id])));
  const areas = {};
  questions.forEach((q, i) => { const a = areaOf(q); (areas[a] ||= { got: 0, max: 0, n: 0, ok: 0 }); areas[a].max += q.points; areas[a].n++; if (r.per[i].ok) { areas[a].got += q.points; areas[a].ok++; } });
  const review = i => `exam.html?r=${round}&view=review&q=${i + 1}`;
  const retry = () => modal('다시 풀기', h('p', {}, '답안과 AIDU 작업 내용(가공 데이터·저장 모델)이 모두 지워지고 60분이 새로 시작됩니다.'), [['취소'], ['다시 풀기', () => {
    for (const s of [localStorage, sessionStorage]) Object.keys(s).filter(k => k.startsWith(`aicebasicx.r${round}.`)).forEach(k => s.removeItem(k));
    location.replace(`exam.html?r=${round}`);
  }, 'primary']]);
  $('result').replaceChildren(
    h('header', { class: 'rs-top' }, h('span', { class: 'a-logo' }, 'AIDU'), h('span', { class: 'rs-tt' }, '시험 결과'), h('span', { class: 'grow' }),
      h('a', { class: 'a-tbtn', href: 'index.html' }, '회차 목록')),
    h('div', { class: 'rs-wrap' },
      h('section', { class: 'rs-card rs-sum' },
        h('div', { class: 'rs-ring ' + (r.pass ? 'pass' : 'fail'), style: `--p: ${pct}%` }, h('div', {}, h('b', {}, r.total), h('span', {}, `/ ${r.max}점`))),
        h('div', { class: 'rs-info' },
          h('div', { class: 'rs-round' }, `${meta.label || round + '회'} · ${meta.title}`),
          h('div', { class: 'rs-verdict ' + (r.pass ? 'pass' : 'fail') }, r.pass ? '합격' : '불합격'),
          h('div', { class: 'muted' }, `정답 ${r.per.filter(p => p.ok).length} / ${questions.length}문항 · 합격 기준 ${Math.ceil(r.max * 0.8)}점`),
          h('div', { class: 'rs-btns' },
            h('a', { class: 'abtn primary', href: review(0) }, '해설 보며 AIDU에서 다시 해보기'),
            h('button', { type: 'button', class: 'abtn line', onclick: retry }, '처음부터 다시 풀기')))),
      h('section', { class: 'rs-card' }, h('div', { class: 'card-t' }, '영역별 점수'),
        h('div', { class: 'rs-areas' }, Object.entries(areas).map(([a, v]) => h('div', { class: 'rs-area' },
          h('div', { class: 'rs-an' }, a, h('span', {}, `${v.ok}/${v.n}문항`)),
          h('div', { class: 'rs-bar' }, h('i', { style: { width: `${(v.got / v.max) * 100}%` } })),
          h('div', { class: 'rs-av' }, `${v.got} / ${v.max}점`))))),
      h('section', { class: 'rs-card' }, h('div', { class: 'card-t' }, '문항별 결과', h('span', { class: 'rs-tip' }, '행을 누르면 해설 화면으로 이동합니다')),
        h('div', { class: 'grid-tbl' }, h('table', { class: 'atbl big rs-tbl' },
          h('thead', {}, h('tr', {}, ['번호', '영역', '배점', '내 답', '정답', '결과'].map(x => h('th', {}, x)))),
          h('tbody', {}, questions.map((q, i) => h('tr', { class: r.per[i].ok ? 'ok' : 'no', onclick: () => location.assign(review(i)) },
            h('td', {}, i + 1), h('td', {}, areaOf(q)), h('td', {}, q.points), h('td', { class: 'rs-a', html: mine(q) }), h('td', { class: 'rs-a', html: answerText(q) }),
            h('td', {}, h('span', { class: 'rs-ox ' + (r.per[i].ok ? 'ok' : 'no') }, r.per[i].ok ? '정답' : '오답'))))))))));
}

main().catch(e => {
  console.error(e);
  $('aidu-root').replaceChildren(h('div', { class: 'empty-st' }, h('p', {}, `화면을 불러오지 못했습니다. 입력한 답안과 남은 시간은 그대로 있습니다. (${e.message})`),
    h('button', { type: 'button', class: 'abtn primary', onclick: () => location.reload() }, '다시 불러오기')));
});
