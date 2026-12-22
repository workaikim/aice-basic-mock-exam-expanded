import { h, icon, chip, pageHeader, toast, modal, btn, spinner, wait, emptyState } from '../ui.js';
import { fmtDate } from './home.js';

const kb = b => `${(b / 1024).toFixed(1)}KB`;

export function render(el, ctx) {
  const st = ctx.state.imp || (ctx.state.imp = { picked: null, enc: 'UTF-8', sep: ',' });
  const left = h('section', { class: 'card imp-l' });
  const right = h('section', { class: 'card imp-r' });

  function pickFile() {
    let sel = st.picked;
    const files = ctx.store.sourceFiles();
    const list = h('div', { class: 'fp-list' });
    const draw = () => list.replaceChildren(...files.map(f => h('div', { class: 'fp-row' + (sel === f.name ? ' on' : ''), onclick: () => { sel = f.name; draw(); }, ondblclick: () => { sel = f.name; done(); close(); } },
      icon('file'), h('span', { class: 'fp-n' }, f.name), h('span', { class: 'fp-s' }, kb(f.bytes)))));
    draw();
    const done = () => { if (!sel) return false; st.picked = sel; drawLeft(); return true; };
    const close = modal('파일 선택', h('div', {}, h('div', { class: 'fp-path' }, '시험 자료 ›'), list), [['취소'], ['열기', done, 'primary']], { closeX: true, cls: 'fp' });
  }
  const radios = (name, opts, key, dis) => h('div', { class: 'rad-g col' + (dis ? ' dis' : '') }, opts.map(([v, l]) => h('label', { class: 'rad' + (st[key] === v ? ' on' : '') },
    h('input', { type: 'radio', name, disabled: dis, checked: st[key] === v, onchange: () => { st[key] = v; drawLeft(); } }), h('span', { class: 'rd' }), l)));

  function drawLeft() {
    const f = st.picked ? ctx.store.sourceFiles().find(x => x.name === st.picked) : null;
    left.replaceChildren(
      h('div', { class: 'card-t' }, h('span', {}, '로컬에서 가져오기')),
      h('div', { class: 'drop', onclick: pickFile, ondragover: e => e.preventDefault(), ondrop: e => { e.preventDefault(); pickFile(); } },
        f ? h('div', { class: 'drop-f' }, icon('file'), h('div', {}, h('b', {}, f.name), h('div', { class: 'muted' }, kb(f.bytes))))
          : [h('div', { class: 'drop-ic' }, icon('download')), h('div', { class: 'drop-t' }, '클릭하거나 파일을 드래그하세요'), h('div', { class: 'drop-s' }, '지원 형식: CSV, XLSX, TSV, TXT')],
        btn('파일 선택', e => { e.stopPropagation(); pickFile(); }, { size: 'sm' })),
      h('div', { class: 'imp-opts' + (f ? '' : ' dis') },
        h('div', {}, h('div', { class: 'sec-l' }, '인코딩'), radios('enc', [['UTF-8', 'UTF-8'], ['CP949', 'CP949(한글)'], ['EUC-KR', 'EUC-KR(한글)']], 'enc', !f)),
        h('div', {}, h('div', { class: 'sec-l' }, '구분자'), radios('sep', [[',', 'Comma ","'], ['\t', 'Tab "\\t"'], ['|', 'Pipe "|"']], 'sep', !f))),
      h('div', { class: 'imp-go' }, btn('데이터 가져오기', doImport, { disabled: !f, cls: 'wide' })));
  }
  async function doImport() {
    const name = st.picked; if (!name) return;
    const done = spinner('데이터를 가져오는 중입니다...'); await wait(700); done();
    if (st.sep !== ',') { modal('알림', h('p', {}, '선택한 구분자로는 컬럼을 나눌 수 없습니다. 구분자를 바꾼 뒤 [데이터 가져오기]를 다시 눌러 주세요.'), [['확인', null, 'primary']]); return; }
    ctx.store.importFile(name); ctx.state.dataset = name; st.picked = null;
    toast(`${name} 데이터를 가져왔습니다.`, 'ok');
    drawLeft(); drawRight();
  }
  function drawRight() {
    const list = ctx.store.imported();
    right.replaceChildren(
      h('div', { class: 'card-t' }, h('span', {}, '데이터셋 목록'), h('span', { class: 'sepd' }, chip(`대상 작업공간: ${ctx.ws}.ezx`))),
      list.length ? h('div', { class: 'ds-grid' }, list.map(n => {
        const ds = ctx.store.dataset(n) || ctx.store.raw;
        const bytes = n === ctx.meta.file ? ctx.store.rawBytes : Math.round(ctx.store.rawBytes * (ds.columns.length / ctx.store.raw.columns.length));
        return h('div', { class: 'ds-card' + (ctx.state.dataset === n ? ' on' : ''), onclick: () => { ctx.state.dataset = n; drawRight(); } },
          h('div', { class: 'ds-ic' }, icon('fileCheck')),
          h('div', { class: 'ds-tx' }, h('b', { title: n }, n), h('div', { class: 'ds-m' }, `${kb(bytes)}  ·  UTF-8  ·  쉼표`), h('div', { class: 'ds-dt' }, fmtDate(ctx.store.importedAt(n)))),
          h('div', { class: 'ds-act' }, icon('exportBox'), icon('x')));
      })) : emptyState('가져온 데이터가 없습니다'));
  }
  drawLeft(); drawRight();
  el.append(h('div', { class: 'pg' }, pageHeader('download', '데이터 가져오기', 'AI 학습에 사용할 데이터를 AIDU 작업공간으로 가져옵니다'), h('div', { class: 'pg-body stk-s' }, left, right)));
}
