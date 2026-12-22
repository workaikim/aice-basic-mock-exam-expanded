// AIDU 환경 설정(실제 AIDU 1.0.4의 설정 모달과 같은 항목): 화면 모드·언어·글자 크기·배율.
// 회차와 관계없이 이 브라우저에 한 번 저장한다. '데이터 초기화'로는 지워지지 않는다(실제 AIDU와 같음).
const KEY = 'aicebasicx.aidu.prefs';
export const DEFAULTS = { theme: 'system', lang: 'ko', font: 'normal', scale: 100 };
// 글자 크기: 실제 AIDU에서 잰 제목 폭 비율 작게 0.8 : 보통 1 : 크게 1.2 (모달은 글자 크기의 영향을 받지 않고 배율만 받는다)
export const FONT_K = { small: 0.8, normal: 1, large: 1.2 };
export const SCALE_MIN = 50, SCALE_MAX = 150, SCALE_STEP = 10;

let prefs = load();
const subs = new Set();
const mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

function load() {
  let p = null;
  try { p = JSON.parse(localStorage.getItem(KEY)); } catch { p = null; }
  return normalize(p && typeof p === 'object' ? p : {});
}
function normalize(raw) {
  const p = { ...DEFAULTS, ...raw };
  if (!['system', 'light', 'dark'].includes(p.theme)) p.theme = DEFAULTS.theme;
  if (!['ko', 'en'].includes(p.lang)) p.lang = DEFAULTS.lang;
  if (!(p.font in FONT_K)) p.font = DEFAULTS.font;
  p.scale = Math.min(SCALE_MAX, Math.max(SCALE_MIN, Math.round(Number(p.scale) / SCALE_STEP) * SCALE_STEP || 100));
  return p;
}

export const getPrefs = () => ({ ...prefs });
export const isDark = () => prefs.theme === 'dark' || (prefs.theme === 'system' && !!(mq && mq.matches));
export const appZoom = () => FONT_K[prefs.font] * (prefs.scale / 100); // AIDU 화면(상단 바·레일·본문)
export const modalZoom = () => prefs.scale / 100; // 모달·드롭다운 목록·토스트

export function setPrefs(patch) {
  prefs = normalize({ ...prefs, ...patch });
  try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch { /* 저장 불가(사생활 모드 등)여도 이번 화면에는 적용 */ }
  apply();
}
export function onPrefs(fn) { subs.add(fn); return () => subs.delete(fn); }

export function apply() {
  const root = document.documentElement;
  root.classList.toggle('a-dark', isDark());
  root.style.setProperty('--a-zoom', String(appZoom()));
  root.style.setProperty('--a-mzoom', String(modalZoom()));
  root.dataset.aLang = prefs.lang;
  subs.forEach(f => { try { f(getPrefs()); } catch { /* noop */ } });
}
if (mq) {
  const onSys = () => { if (prefs.theme === 'system') apply(); };
  if (mq.addEventListener) mq.addEventListener('change', onSys); else if (mq.addListener) mq.addListener(onSys);
}
