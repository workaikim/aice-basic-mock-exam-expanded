// 설정 카드를 다시 그려도 목록·설정 상자의 스크롤 위치를 유지한다.
// 페이지들은 선택이 바뀔 때마다 카드 내용을 replaceChildren으로 새로 만들기 때문에, 새로 생긴 상자는
// 스크롤이 맨 위(0)에서 시작한다. 실제 AIDU는 클릭한 위치가 그대로 보이므로, 상자마다 스크롤 값을 기억해 두었다가
// 같은 자리에 같은 상자가 다시 생기면 그리기 직전(MutationObserver 마이크로태스크)에 되돌린다.
const SEL = '.cl-box, .pc-c2, .dl-par-s, .sim-box';
const mem = new Map(); // key -> { top, names }

// 상자의 자리: 본문까지 올라가며 '클래스#같은 클래스 형제 중 순번'을 잇고, 바로 앞 제목(.sec-l)이 있으면 함께 쓴다
// (시각화 유형을 바꾸면 같은 순번에 다른 목록이 오므로 'Y 컬럼 선택'·'X 컬럼 선택' 같은 제목으로 구분)
function keyOf(el, root) {
  const parts = [];
  for (let n = el; n && n !== root; n = n.parentElement) {
    const cls = n.className && typeof n.className === 'string' ? n.className.split(/\s+/)[0] : n.tagName;
    let i = 0;
    for (let s = n.previousElementSibling; s; s = s.previousElementSibling) if (s.classList.contains(cls)) i++;
    let lb = '';
    for (let s = n.previousElementSibling; s; s = s.previousElementSibling) if (s.classList.contains('sec-l')) { lb = (s.firstElementChild || s).textContent.trim(); break; } // '모두 선택/해제' 버튼 글자는 빼고 제목만
    parts.push(`${cls}#${i}${lb ? '@' + lb : ''}`);
  }
  return parts.reverse().join('>');
}
// 컬럼 목록은 데이터가 바뀌면(겹치는 컬럼이 거의 없으면) 처음부터 보여 준다
const namesOf = el => (el.classList.contains('cl-box') ? [...el.querySelectorAll('.cl-row')].map(r => r.title) : null);
function similar(a, b) {
  if (!a || !b) return true;
  if (!a.length || !b.length) return false;
  const s = new Set(a);
  return b.filter(x => s.has(x)).length >= Math.min(a.length, b.length) / 2;
}

export function keepScroll(root) {
  const save = el => mem.set(keyOf(el, root), { top: el.scrollTop, names: namesOf(el) });
  root.addEventListener('scroll', e => { if (e.target instanceof Element && e.target.matches(SEL)) save(e.target); }, true);
  // scroll 이벤트는 다음 화면 그리기 때 늦게 오므로, 다시 그리기를 부르는 조작(클릭·키·값 변경) 직전에 모든 상자를 한 번 더 적어 둔다.
  // 드롭다운 목록은 본문 밖(body)에 뜨므로 document에서 받는다.
  const snap = () => root.querySelectorAll(SEL).forEach(save);
  for (const t of ['pointerdown', 'click', 'keydown', 'change', 'input']) document.addEventListener(t, snap, true);
  const restore = el => {
    const m = mem.get(keyOf(el, root));
    if (!m || !m.top || !similar(m.names, namesOf(el))) return;
    el.scrollTop = m.top;
  };
  new MutationObserver(recs => {
    for (const r of recs) for (const n of r.addedNodes) {
      if (!(n instanceof Element) || !n.isConnected) continue;
      if (n.matches(SEL)) restore(n);
      n.querySelectorAll(SEL).forEach(restore);
    }
  }).observe(root, { childList: true, subtree: true });
  return () => mem.clear(); // 다른 메뉴로 이동할 때 호출: 새 페이지는 맨 위부터
}
