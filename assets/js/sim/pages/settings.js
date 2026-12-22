// 설정 모달 — 실제 AIDU 1.0.4의 '설정'(왼쪽 레일 맨 아래 톱니바퀴)을 그대로 옮겼다.
// 항목·문구·순서는 실제 앱을 직접 조작하며 받아 적은 것(한국어/English 모두). 배율 안내문의 '5% steps'는 실제 English 문구 그대로(실제 동작은 10%씩).
import { h, icon, toast } from '../ui.js';
import { getPrefs, setPrefs, onPrefs, SCALE_MIN, SCALE_MAX, SCALE_STEP } from '../prefs.js';
import { L } from '../i18n.js';

const VERSION = 'AIDU 1.0.4';

const THEMES = [
  ['system', 'sys', '시스템', 'System', '시스템 설정을 따라 자동으로 변경됩니다', 'Follows the system setting automatically'],
  ['light', 'sun', '라이트', 'Light', '밝은 테마가 적용됩니다', 'Light theme is applied'],
  ['dark', 'moon', '다크', 'Dark', '어두운 테마가 적용됩니다', 'Dark theme is applied'],
];
const FONTS = [
  ['small', 'A↓', '작게', 'Small', '기본 글자 크기 기준을 작게 사용합니다.', 'Use a smaller base font scale.'],
  ['normal', 'AA', '보통', 'Normal', '기본 글자 크기 기준을 기본값으로 사용합니다.', 'Use the default base font scale.'],
  ['large', 'A↑', '크게', 'Large', '기본 글자 크기 기준을 크게 사용합니다.', 'Use a larger base font scale.'],
];

let openClose = null;

export function openSettings() {
  if (openClose) return;
  const back = h('div', { class: 'a-modal-back' });
  const body = h('div', { class: 'sd-b' });
  const title = h('span', {});
  const closeBtn = h('button', { type: 'button', class: 'abtn line sd-close' });
  const xBtn = h('button', { type: 'button', class: 'am-x', 'aria-label': 'close' }, icon('x'));
  const box = h('div', { class: 'a-modal set-dlg', role: 'dialog', 'aria-modal': 'true' },
    h('div', { class: 'sd-h' }, title, xBtn), body, h('div', { class: 'sd-f' }, closeBtn));
  back.append(box);

  const onKey = e => { if (e.key === 'Escape' && !document.querySelector('.a-modal.lic-dlg')) close(); };
  const off = onPrefs(() => draw());
  function close() { off(); document.removeEventListener('keydown', onKey); back.remove(); openClose = null; }
  xBtn.onclick = close; closeBtn.onclick = close;
  back.addEventListener('mousedown', e => { if (e.target === back) close(); });
  document.addEventListener('keydown', onKey);

  function draw() {
    const p = getPrefs();
    const top = body.scrollTop;
    title.textContent = L('설정', 'Settings');
    closeBtn.textContent = L('닫기', 'Close');
    const opt = (on, onclick, ...kids) => h('button', { type: 'button', class: 'sd-o' + (on ? ' on' : ''), 'aria-pressed': String(on), onclick }, ...kids);
    const desc = t => h('p', { class: 'sd-d' }, t);
    const sec = (label, ...kids) => h('section', { class: 'sd-s' }, h('div', { class: 'sd-l' }, ...[].concat(label)), ...kids);
    const th = THEMES.find(t => t[0] === p.theme), fo = FONTS.find(f => f[0] === p.font);
    const step = d => setPrefs({ scale: Math.min(SCALE_MAX, Math.max(SCALE_MIN, p.scale + d)) });

    body.replaceChildren(
      sec(L('버전 정보', 'Version Information'),
        h('p', { class: 'sd-ver' }, `Version: ${VERSION}`),
        h('button', { type: 'button', class: 'sd-link', onclick: openLicenses }, 'Open Source Licenses')),
      sec(L('화면 모드', 'Screen Mode'),
        h('div', { class: 'sd-row c3' }, THEMES.map(([v, ic, ko, en]) => opt(p.theme === v, () => setPrefs({ theme: v }), icon(ic, 'sd-ic'), h('span', {}, L(ko, en))))),
        desc(L(th[4], th[5]))),
      sec(L('언어 설정', 'Language Settings'),
        h('div', { class: 'sd-row c2' }, opt(p.lang === 'ko', () => setPrefs({ lang: 'ko' }), '한국어'), opt(p.lang === 'en', () => setPrefs({ lang: 'en' }), 'English')),
        desc(p.lang === 'en' ? 'Displayed in English' : '한국어로 표시됩니다')),
      sec(L('글자 크기', 'Font Size'),
        h('div', { class: 'sd-row c3' }, FONTS.map(([v, gl, ko, en]) => opt(p.font === v, () => setPrefs({ font: v }), h('span', { class: 'sd-gl' }, gl), h('span', {}, L(ko, en))))),
        desc(L(fo[4], fo[5]))),
      sec([L('배율 설정', 'Display Scale'), h('button', { type: 'button', class: 'sd-reset', title: L('100%로 되돌리기', 'Reset to 100%'), onclick: () => setPrefs({ scale: 100 }) }, icon('reset'))],
        h('div', { class: 'sd-row c3' },
          h('button', { type: 'button', class: 'sd-o', disabled: p.scale <= SCALE_MIN, 'aria-label': 'zoom out', onclick: () => step(-SCALE_STEP) }, icon('zout', 'sd-ic')),
          h('div', { class: 'sd-val' }, `${p.scale}%`),
          h('button', { type: 'button', class: 'sd-o', disabled: p.scale >= SCALE_MAX, 'aria-label': 'zoom in', onclick: () => step(SCALE_STEP) }, icon('zin', 'sd-ic'))),
        desc(L('앱 배율을 50%~150% 범위에서 10% 단위로 조정합니다.', 'Adjust app scale from 50% to 150% in 5% steps.'))),
      sec(L('앱 로그', 'App Logs'),
        h('button', { type: 'button', class: 'sd-o sd-wide', onclick: () => toast(L('모의고사 환경에서는 앱 로그 추출을 지원하지 않습니다.', 'Exporting app logs is not supported in the mock exam.')) }, L('앱 로그 추출', 'Export App Logs')),
        desc(L('logs 폴더를 압축하여 기본 다운로드 폴더에 저장합니다.', 'Compress logs folder and save it to your Downloads directory.'))),
      sec(L('앱 업데이트', 'App Update'),
        h('button', { type: 'button', class: 'sd-o sd-wide', onclick: () => toast(L(`현재 최신 버전입니다. (${VERSION})`, `You are using the latest version. (${VERSION})`), 'ok') }, L('업데이트 확인', 'Check for Updates')),
        desc(L('최신 버전을 확인하고 앱을 업데이트합니다.', 'Check for the latest version and update the app.'))),
    );
    body.scrollTop = top;
  }
  draw();
  document.body.append(back);
  openClose = close;
  closeBtn.focus({ preventScroll: true });
}

// 실제 AIDU는 'Open Source Licenses'를 누르면 라이선스 고지 창이 따로 뜬다. 여기서는 이 모의고사가 쓰는 오픈소스를 보여 준다.
const LICENSES = [
  ['Plotly.js', '2.35.2', 'MIT License', 'Copyright (c) 2021 Plotly, Inc.', 'https://github.com/plotly/plotly.js'],
  ['Pretendard', '1.3.9', 'SIL Open Font License 1.1', 'Copyright (c) 2021, Kil Hyung-jin', 'https://github.com/orioncactus/pretendard'],
];
function openLicenses() {
  const back = h('div', { class: 'a-modal-back' });
  const onKey = e => { if (e.key === 'Escape') close(); };
  const close = () => { document.removeEventListener('keydown', onKey); back.remove(); };
  back.append(h('div', { class: 'a-modal set-dlg lic-dlg', role: 'dialog', 'aria-modal': 'true' },
    h('div', { class: 'sd-h' }, h('span', {}, 'Open Source Licenses'), h('button', { type: 'button', class: 'am-x', 'aria-label': 'close', onclick: close }, icon('x'))),
    h('div', { class: 'sd-b' }, LICENSES.map(([n, v, lic, c, url]) => h('section', { class: 'sd-s' },
      h('div', { class: 'sd-l' }, `${n} ${v}`), h('p', { class: 'sd-ver' }, lic), h('p', { class: 'sd-d' }, c), h('p', { class: 'sd-d' }, url)))),
    h('div', { class: 'sd-f' }, h('button', { type: 'button', class: 'abtn line sd-close', onclick: close }, L('닫기', 'Close')))));
  back.addEventListener('mousedown', e => { if (e.target === back) close(); });
  document.addEventListener('keydown', onKey);
  document.body.append(back);
}
