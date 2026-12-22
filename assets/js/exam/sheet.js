// 오른쪽 문제 패널: 문제 상황 / 문항 1개씩 보기 / 번호판 / 체크 표시 / 제출 후 해설 모드
import { h } from '../sim/ui.js';

const MARK = '①②③④⑤';
export const blank = a => a === undefined || a === null || String(a).trim() === '';
const AREAS = [
  ['딥러닝', /딥러닝|Epoch|epoch|Learning Curve|=====/],
  ['머신러닝', /머신러닝|ML 모델|AUC|Accuracy|R2|MAE|RMSE|교차 검증/],
  ['AI 모델 활용', /모델 활용|시뮬레이션|예측하기/],
  ['데이터 가공', /가공|결측값 대체|결측치를|imputer|스케일|인코딩|encoder|필터|_IM|_processed/],
  ['데이터 시각화', /시각화|히트맵|박스차트|산점도|분포|상관/],
  ['기초정보분석', /기초정보분석|관측치|평균|결측치\(missing\)|최빈값|표준편차|분위수|distinct|데이터 범위/],
  ['데이터 가져오기', /가져오기|인코딩|구분자/],
];
export function areaOf(q) {
  if (q.area) return q.area;
  const t = (q.text + ' ' + (q.bullets || []).join(' ')).replace(/<[^>]+>/g, '');
  for (const [a, re] of AREAS) if (re.test(t)) return a;
  return '기타';
}
export const choiceText = (q, v) => (q.choices[v - 1] !== undefined ? `${MARK[v - 1]} ${q.choices[v - 1]}` : '');
export const answerText = q => (q.type === 'choice' ? choiceText(q, Number(q.answer)) : String(q.answer));

// root: 패널 본문 요소. st: { meta, questions, answers, flags, onAnswer(id, v), onFlag(id, on), review: null | per[] }
export function mountSheet(root, st) {
  const { meta, questions } = st;
  let cur = -1; // -1 = 문제 상황
  const nav = h('div', { class: 'qs-nav' });
  const body = h('div', { class: 'qs-body' });
  const foot = h('div', { class: 'qs-foot' });
  root.replaceChildren(nav, body, foot);

  const stateOf = (q, i) => {
    if (st.review) return st.review[i].ok ? 'ok' : 'no';
    if (blank(st.answers[q.id])) return '';
    if (st.study && st.study.show) return st.study.grade(q, st.answers[q.id]) ? 'ok' : 'no';
    return 'done';
  };
  function drawNav() {
    nav.replaceChildren(
      h('button', { type: 'button', class: 'qs-scen' + (cur === -1 ? ' cur' : ''), onclick: () => go(-1) }, '문제 상황'),
      h('div', { class: 'qs-nums' }, questions.map((q, i) => h('button', {
        type: 'button', class: `qs-n ${stateOf(q, i)}${i === cur ? ' cur' : ''}${st.flags[q.id] ? ' flag' : ''}`, onclick: () => go(i), title: `문제 ${i + 1}`,
      }, i + 1))),
      st.review ? h('div', { class: 'qs-legend' }, h('span', { class: 'lg ok' }, '정답'), h('span', { class: 'lg no' }, '오답·무응답'))
        : st.study && st.study.show ? h('div', { class: 'qs-legend' }, h('span', { class: 'lg ok' }, '맞힘'), h('span', { class: 'lg no' }, '틀림'), h('span', { class: 'lg' }, '안 함'))
        : st.study ? h('div', { class: 'qs-legend' }, h('span', { class: 'lg done' }, '답함'), h('span', { class: 'lg' }, '안 함'))
        : h('div', { class: 'qs-legend' }, h('span', { class: 'lg done' }, '답함'), h('span', { class: 'lg' }, '안 함'), h('span', { class: 'lg flag' }, '다시 볼 문제')));
  }
  function scenario() {
    return h('div', { class: 'qs-scen-b' },
      h('div', { class: 'qs-k' }, '문제 상황'),
      h('p', { class: 'qs-p' }, meta.scenario),
      meta.mission ? h('div', { class: 'qs-mission' }, h('span', { class: 'qs-mk' }, '과제'), h('span', {}, meta.mission)) : null,
      h('div', { class: 'qs-k' }, '데이터 파일'),
      h('div', { class: 'qs-file' }, h('span', { class: 'qs-fn' }, meta.file), h('span', { class: 'qs-fr' }, `${Number(meta.rows).toLocaleString('en-US')}행 · ${meta.columns.length}개 컬럼`)),
      h('div', { class: 'qs-k' }, '컬럼 설명'),
      h('table', { class: 'qs-cols' }, h('tbody', {}, meta.columns.map(c => h('tr', { class: c.name === meta.target ? 'tg' : '' },
        h('td', {}, c.name, c.name === meta.target ? h('span', { class: 'qs-tg' }, '타깃') : null), h('td', {}, c.desc))))),
      h('button', { type: 'button', class: 'qs-start', onclick: () => go(0) }, st.review ? '해설 보기 시작' : st.study ? '1번 문제부터 해설 보며 풀기' : '1번 문제부터 풀기'));
  }
  const expBlocks = q => [
    h('div', { class: 'qs-row' }, h('span', { class: 'qs-rk' }, '정답'), h('span', { class: 'qs-rvv ans', html: answerText(q) })),
    q.explain ? h('div', { class: 'qs-exp' }, h('div', { class: 'qs-k' }, '해설'), h('div', { html: q.explain })) : null,
    q.steps ? h('div', { class: 'qs-exp' }, h('div', { class: 'qs-k' }, 'AIDU 풀이 순서'), h('ol', {}, q.steps.map(s => h('li', { html: s })))) : null,
  ];
  function studyExp(q) {
    if (!st.study.show) return null;
    const v = st.answers[q.id];
    const ok = !blank(v) && st.study.grade(q, v);
    return h('div', { class: 'qs-rev qs-study' },
      blank(v) ? h('div', { class: 'qs-rv none' }, h('span', { class: 'qs-badge' }, '아직 답하지 않음'), h('span', { class: 'qs-got' }, '답을 고르면 바로 채점됩니다'))
        : h('div', { class: 'qs-rv ' + (ok ? 'ok' : 'no') }, h('span', { class: 'qs-badge' }, ok ? '맞혔습니다' : '틀렸습니다'), h('span', { class: 'qs-got' }, `${q.points}점 문항`)),
      ...expBlocks(q));
  }
  function answerBox(q) {
    const input = inputBox(q);
    return st.study ? h('div', {}, input, studyExp(q)) : input;
  }
  function inputBox(q) {
    const v = st.answers[q.id];
    if (st.review) {
      const ok = st.review[questions.indexOf(q)].ok;
      return h('div', { class: 'qs-rev' },
        h('div', { class: 'qs-rv ' + (ok ? 'ok' : 'no') }, h('span', { class: 'qs-badge' }, ok ? '정답' : '오답'), h('span', { class: 'qs-got' }, `${ok ? q.points : 0} / ${q.points}점`)),
        h('div', { class: 'qs-row' }, h('span', { class: 'qs-rk' }, '내 답'), h('span', { class: 'qs-rvv', html: blank(v) ? '<i>(무응답)</i>' : (q.type === 'choice' ? choiceText(q, Number(v)) : escapeHtml(String(v))) })),
        ...expBlocks(q));
    }
    if (q.type === 'choice') {
      return h('div', { class: 'qs-choices' }, q.choices.map((c, j) => h('button', {
        type: 'button', class: 'qs-ch' + (Number(v) === j + 1 ? ' on' : ''), onclick: () => { st.onAnswer(q.id, j + 1); draw(); },
      }, h('span', { class: 'qs-cn' }, MARK[j]), h('span', { class: 'qs-ct', html: c }))));
    }
    const inp = h('input', { class: 'qs-inp', type: 'text', inputmode: q.type === 'number' ? 'decimal' : 'text', value: v ?? '', placeholder: q.type === 'number' ? '숫자로 입력' : '답을 입력', oninput: e => { st.onAnswer(q.id, e.target.value); drawNav(); }, onchange: () => { if (st.study) body.replaceChildren(question(cur)); /* 번호판·다음 버튼까지 다시 그리면 누르던 첫 클릭이 사라진다 */ }, onkeydown: e => { if (e.key === 'Enter' && st.study) draw(); } });
    return h('label', { class: 'qs-ans' }, h('span', { class: 'qs-k' }, '답안'), inp, h('span', { class: 'qs-hint' }, q.type === 'number' ? '숫자만 입력 (쉼표·단위 없이)' : '대소문자·띄어쓰기는 구분하지 않습니다'));
  }
  function question(i) {
    const q = questions[i];
    return h('div', { class: 'qs-q' },
      h('div', { class: 'qs-qh' }, h('span', { class: 'qs-no' }, `문제 ${i + 1}`), h('span', { class: 'qs-area' }, areaOf(q)), h('span', { class: 'qs-pt' }, `${q.points}점`),
        st.review || st.study ? null : h('button', { type: 'button', class: 'qs-flag' + (st.flags[q.id] ? ' on' : ''), onclick: () => { st.onFlag(q.id, !st.flags[q.id]); draw(); } }, st.flags[q.id] ? '★ 다시 볼 문제' : '☆ 다시 볼 문제')),
      h('div', { class: 'qs-text', html: q.text }),
      q.bullets ? h('div', { class: 'qs-cond' }, h('div', { class: 'qs-k' }, '조건'), h('ul', {}, q.bullets.map(b => h('li', { html: b })))) : null,
      answerBox(q));
  }
  function drawFoot() {
    foot.replaceChildren(
      h('button', { type: 'button', class: 'qs-mv', disabled: cur <= -1, onclick: () => go(cur - 1) }, '‹ 이전'),
      h('span', { class: 'qs-pos' }, cur === -1 ? '문제 상황' : `${cur + 1} / ${questions.length}`),
      h('button', { type: 'button', class: 'qs-mv primary', disabled: cur >= questions.length - 1, onclick: () => go(cur + 1) }, '다음 ›'));
  }
  function draw() {
    drawNav();
    body.replaceChildren(cur === -1 ? scenario() : question(cur));
    drawFoot();
  }
  function go(i) { cur = Math.max(-1, Math.min(questions.length - 1, i)); draw(); body.scrollTop = 0; }
  draw();
  return { go, redraw: draw, cur: () => cur };
}
function escapeHtml(t) { return t.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
export { escapeHtml };
