import { h, pageHeader, settingsCard, resultCard, label, colList, allToggle, slider, btn, dropdown, emptyState, chartCard, toast, spinner, wait, sliceDs, COLORS } from '../ui.js';
import { corrMatrix, isNull, histogram } from '../../core/stats.js';
import { names, curName, dataDropdown, noDataText } from './common.js';

const TYPES = [['scatter', '산점도'], ['heatmap', '히트맵'], ['box', '박스차트'], ['dist', '분포차트'], ['wordcloud', '워드클라우드']];
const isNum = c => c.dtype !== 'object';
const hueOk = c => c.dtype === 'int64' || c.dtype === 'object';
const trim3 = v => (v === null ? '' : String(Number(v.toFixed(3))));
// 실제 AIDU 산점도는 D3 색(파랑·주황·초록 …)을 쓴다
const D3 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'];
const RDBU_R = ['rgb(5,48,97)', 'rgb(33,102,172)', 'rgb(67,147,195)', 'rgb(146,197,222)', 'rgb(209,229,240)', 'rgb(247,247,247)',
  'rgb(253,219,199)', 'rgb(244,165,130)', 'rgb(214,96,77)', 'rgb(178,24,43)', 'rgb(103,0,31)'].map((c, i) => [i / 10, c]);

export function render(el, ctx) {
  const list = names(ctx);
  const st = ctx.state.viz && list.includes(ctx.state.viz.name) ? ctx.state.viz : (ctx.state.viz = { name: curName(ctx, list), type: 'scatter', range: 1000, sc: null, hm: null, y: null, x: null, d: null, hue: null });
  const rc = resultCard('시각화 분석 결과');
  const c1 = h('div'), c2 = h('div');
  const ds = () => ctx.store.dataset(st.name);

  function drawSet() {
    const D = st.name ? ds() : null;
    const cols = D ? D.columns : [];
    const items = f => cols.filter(f).map(c => ({ name: c.name, dtype: c.dtype }));
    const nums = items(isNum), all = items(() => true);
    if (D) {
      if (!st.sc || st.sc.some(n => !cols.some(c => c.name === n))) st.sc = nums.slice(0, 5).map(i => i.name);
      if (!st.hm || st.hm.some(n => !nums.some(c => c.name === n))) st.hm = nums.map(i => i.name);
      if (!st.y || !nums.some(i => i.name === st.y)) st.y = nums[0] && nums[0].name;
      if (!st.d || !all.some(i => i.name === st.d)) st.d = all[0] && all[0].name;
      if (st.hue && !cols.some(c => c.name === st.hue)) st.hue = null;
      if (st.x && !cols.some(c => c.name === st.x)) st.x = null;
    }
    const k1 = [label('작업 데이터 선택'), dataDropdown(ctx, st.name, v => { st.name = v; st.sc = st.hm = st.y = st.d = st.x = st.hue = null; drawSet(); rc.chip(`대상 데이터: ${v}`); }),
      label('시각화 유형'), dropdown(TYPES, st.type, v => { st.type = v; drawSet(); })];
    if (st.type === 'scatter') {
      const allOn = (st.sc || []).length > 0; // 데이터를 가져오기 전(st.sc 없음)에도 화면이 깨지지 않게
      k1.push(label('컬럼 선택', D ? allToggle(allOn, () => { st.sc = allOn ? [] : nums.slice(0, 5).map(i => i.name); drawSet(); }) : null),
        colList({ items: nums, mode: 'multi', selected: st.sc || [], onChange: v => { if (v.length > 5) { toast('최대 5개까지 선택할 수 있습니다.'); return drawSet(); } st.sc = v; drawSet(); }, height: 300, footRight: '최대 5' }));
    } else if (st.type === 'heatmap') {
      const allOn = (st.hm || []).length === nums.length;
      k1.push(label('컬럼 선택', D ? allToggle(allOn, () => { st.hm = allOn ? [] : nums.map(i => i.name); drawSet(); }) : null),
        colList({ items: nums, mode: 'multi', selected: st.hm || [], onChange: v => { st.hm = v; drawSet(); }, height: 300 }));
    } else if (st.type === 'box') {
      k1.push(label('Y 컬럼 선택'), colList({ items: nums, mode: 'single', selected: st.y, onChange: v => { st.y = v; drawSet(); }, height: 170, footRight: '최소 1 / 최대 1' }),
        label('X 컬럼 선택'), colList({ items: items(hueOk), mode: 'single', toggle: true, selected: st.x, onChange: v => { st.x = v; drawSet(); }, height: 170, footRight: '최대 1' }));
    } else if (st.type === 'dist') {
      k1.push(label('X 컬럼 선택'), colList({ items: all, mode: 'single', selected: st.d, onChange: v => { st.d = v; drawSet(); }, height: 300, footRight: '최소 1 / 최대 1' }));
    } else {
      k1.push(label('컬럼 선택'), colList({ items: items(c => c.dtype === 'object'), mode: 'single', selected: null, onChange: () => {}, height: 300, footRight: '최소 1 / 최대 1' }));
    }
    c1.replaceChildren(...k1);
    const k2 = [label('데이터 범위'), D ? slider({ min: 0, max: D.rows, value: Math.min(st.range, D.rows), onChange: v => { st.range = v; } }) : null];
    if (st.type !== 'heatmap' && st.type !== 'wordcloud') {
      k2.push(h('div', { class: 'hr' }), label('Hue 컬럼 선택'), colList({ items: items(hueOk), mode: 'single', toggle: true, selected: st.hue, onChange: v => { st.hue = v; drawSet(); }, height: 230, footRight: '최대 1' }));
    }
    k2.push(h('div', { class: 'go' }, btn('분석하기', run, { disabled: !D })));
    c2.replaceChildren(...k2);
  }
  // 값의 종류가 아주 많은 컬럼(번호 등)은 막대·상자가 수천 개가 되어 멈추므로 앞에 나온 max종류만 그린다
  function topOnly(D, col, max, name) {
    const s = new Set(); for (const v of D.data[col]) { s.add(v); if (s.size > max) break; }
    if (s.size <= max) return D;
    const keep = new Set([...s].slice(0, max)), ix = []; D.data[col].forEach((v, i) => { if (keep.has(v)) ix.push(i); });
    const data = {}; for (const c of D.columns) data[c.name] = ix.map(i => D.data[c.name][i]);
    toast(`${name}의 값 종류가 많아 앞의 ${max}종류만 그렸습니다.`);
    return { ...D, data, rows: ix.length };
  }
  function groups(D, col, max) {
    if (!col) return [[null, Array.from({ length: D.rows }, (_, i) => i)]];
    const m = new Map();
    D.data[col].forEach((v, i) => { const k = isNull(v) ? 'NaN' : String(v); if (!m.has(k)) m.set(k, []); m.get(k).push(i); });
    if (m.size > max) {
      const all = [...m.entries()], rest = all.slice(max - 1).flatMap(e => e[1]);
      toast(`Hue 컬럼의 값 종류가 많아 앞의 ${max - 1}종류만 색으로 구분하고 나머지는 '기타'로 묶었습니다.`);
      return [...all.slice(0, max - 1), ['기타', rest]];
    }
    return [...m.entries()]; // 실제 AIDU처럼 데이터에 처음 나온 순서(정렬하지 않음)
  }
  const pick = (arr, idx) => idx.map(i => arr[i]);
  async function run() {
    const D0 = ds(); if (!D0) return;
    if (st.type === 'wordcloud') return toast('모의고사 환경에서는 워드클라우드를 지원하지 않습니다. (AICE BASIC 시험 범위 외)');
    if (st.type === 'scatter' && !(st.sc || []).length) return toast('컬럼을 1개 이상 선택하세요.');
    if (st.type === 'heatmap' && (st.hm || []).length < 2) return toast('컬럼을 2개 이상 선택하세요.');
    if (!D0.rows) return toast('데이터에 남은 행이 없습니다. 데이터 가공에서 되돌리거나 원본 데이터를 선택하세요.');
    if ((st.type === 'box' && !st.y) || (st.type === 'dist' && !st.d)) return toast('그릴 수 있는 컬럼이 없습니다. 작업 데이터를 확인해 주세요.');
    const done = spinner('시각화 중입니다...'); await wait(450); done();
    let D = sliceDs(D0, Math.max(1, Math.min(st.range, D0.rows)));
    if (st.type === 'scatter') { // 점이 너무 많으면 브라우저가 멈추므로 고르게 골라 그린다
      const n2 = st.sc.length ** 2, max = Math.floor(9000 / n2);
      if (D.rows > max) {
        const ix = Array.from({ length: max }, (_, i) => Math.floor((i * D.rows) / max)), data = {};
        for (const c of D.columns) data[c.name] = ix.map(i => D.data[c.name][i]);
        D = { ...D, data, rows: max }; toast(`점이 많아 ${max.toLocaleString('en-US')}개 행만 고르게 골라 그렸습니다.`);
      }
    }
    if (st.type === 'box' && st.x) D = topOnly(D, st.x, 60, 'X 컬럼');
    if (st.type === 'dist' && D.columns.find(c => c.name === st.d).dtype === 'object') D = topOnly(D, st.d, 300, '이 컬럼');
    const G = groups(D, st.type === 'heatmap' ? null : st.hue, st.type === 'scatter' ? Math.max(12, Math.floor(300 / st.sc.length ** 2)) : 40);
    let cc;
    if (st.type === 'scatter') {
      // 실제 AIDU: 선택 컬럼끼리의 산점도 행렬(대각선은 자기 자신 → 직선)
      const cols = st.sc, n = cols.length, gap = n > 1 ? 0.035 : 0;
      cc = chartCard('산점도', { height: Math.max(420, n * 125 + 60) });
      cc.plotEl.style.minWidth = (n * 110 + 110) + 'px'; // 좁은 화면(휴대폰)에서 칸이 찌그러지지 않게 — 넘치면 카드 안에서 좌우로 밀어 본다
      const traces = [], layout = { margin: { l: 84, r: 20, t: 16, b: 50 }, dragmode: 'select', showlegend: !!st.hue, legend: { title: { text: st.hue || '' } } };
      cols.forEach((cy, i) => cols.forEach((cx, j) => {
        const k = i * n + j + 1, xa = 'xaxis' + (k === 1 ? '' : k), ya = 'yaxis' + (k === 1 ? '' : k);
        layout[xa] = { domain: [j / n + gap, (j + 1) / n - gap], anchor: 'y' + (k === 1 ? '' : k), automargin: false, title: i === n - 1 ? { text: cx, standoff: 4 } : undefined, nticks: 5 };
        layout[ya] = { domain: [1 - (i + 1) / n + gap, 1 - i / n - gap], anchor: 'x' + (k === 1 ? '' : k), automargin: false, title: j === 0 ? { text: cy, standoff: 4 } : undefined, nticks: 4 };
        G.forEach(([g, idx], gi) => traces.push({
          type: 'scatter', mode: 'markers', xaxis: 'x' + (k === 1 ? '' : k), yaxis: 'y' + (k === 1 ? '' : k),
          x: pick(D.data[cx], idx), y: pick(D.data[cy], idx), name: g ?? '', legendgroup: g ?? '', showlegend: !!st.hue && k === 1,
          marker: { color: D3[gi % D3.length], size: 5 },
          hovertemplate: `${cx}=%{x}<br>${cy}=%{y}<extra>${g ?? ''}</extra>`,
        }));
      }));
      cc.draw(traces, layout);
    } else if (st.type === 'heatmap') {
      const cols = st.hm.length > 60 ? st.hm.slice(0, 60) : st.hm; if (st.hm.length > 60) toast('컬럼이 많아 앞의 60개만 그렸습니다.');
      const m = corrMatrix(D.data, cols);
      const z = cols.map(a => cols.map(b => m[a][b]));
      cc = chartCard('히트맵', { height: Math.max(460, cols.length * 44 + 140) });
      cc.plotEl.style.minWidth = (cols.length * 40 + 170) + 'px';
      // AIDU와 같은 색: plotly RdBu_r (+1 진한 빨강 · 0 흰색 · −1 진한 파랑)
      cc.draw([{ type: 'heatmap', x: cols, y: cols, z, zmin: -1, zmax: 1, colorscale: RDBU_R,
        text: z.map(r => r.map(trim3)), texttemplate: '%{text}', textfont: { size: 11, shadow: 'none' }, xgap: 0, ygap: 0,
        hovertemplate: 'x: %{x}<br>y: %{y}<br>color: %{z}<extra></extra>' }],
      { margin: { l: 130, r: 20, t: 20, b: 90 }, xaxis: { gridcolor: 'rgba(0,0,0,0)', showline: false, zeroline: false }, yaxis: { gridcolor: 'rgba(0,0,0,0)', showline: false, zeroline: false } });
      // 칸이 좁으면(문제 패널을 연 상태 등) 숫자가 겹치지 않게 글자 크기를 칸 폭에 맞춘다
      const fit = () => {
        const fl = cc.plotEl._fullLayout; if (!fl || !fl.xaxis) return;
        const size = Math.max(7, Math.min(11, Math.floor(fl.xaxis._length / cols.length / 4.2)));
        if (cc.plotEl.data?.[0]?.textfont?.size !== size) window.Plotly.restyle(cc.plotEl, { 'textfont.size': size });
      };
      requestAnimationFrame(() => requestAnimationFrame(() => { fit(); cc.plotEl.on?.('plotly_afterplot', fit); }));
    } else if (st.type === 'box') {
      cc = chartCard('박스차트', { height: 480 });
      cc.draw(G.map(([k, idx], gi) => ({
        type: 'box', name: k ?? '', showlegend: !!st.hue, y: pick(D.data[st.y], idx),
        x: st.x ? pick(D.data[st.x], idx).map(v => (isNull(v) ? 'NaN' : String(v))) : undefined,
        quartilemethod: 'linear', marker: { color: COLORS[gi % COLORS.length] }, offsetgroup: k ?? undefined,
      })), { boxmode: st.hue ? 'group' : undefined, yaxis: { title: { text: st.y } }, xaxis: { title: { text: st.x || '' } }, legend: { title: { text: st.hue || '' } } });
    } else {
      const col = D.columns.find(c => c.name === st.d);
      cc = chartCard('분포차트', { height: 480 });
      const hb = isNum(col) ? histogram(D.data[st.d]) : null;
      const xbins = hb && { start: hb.start, end: hb.start + hb.width * Math.max(1, hb.counts.length), size: hb.width };
      cc.draw(G.map(([k, idx], gi) => {
        const v = pick(D.data[st.d], idx).filter(x => !isNull(x));
        return isNum(col) ? { type: 'histogram', name: k ?? '', showlegend: !!st.hue, x: v, autobinx: false, xbins, hovertemplate: '구간: %{x}<br>count: %{y}<extra>' + (k ?? '') + '</extra>', marker: { color: COLORS[gi % COLORS.length] } }
          : { type: 'histogram', name: k ?? '', showlegend: !!st.hue, x: v.map(String), marker: { color: COLORS[gi % COLORS.length] } };
      }), { barmode: st.hue ? 'stack' : undefined, bargap: 0, xaxis: { title: { text: st.d } }, yaxis: { title: { text: 'count' } }, legend: { title: { text: st.hue || '' }, traceorder: 'normal' } });
    }
    rc.body.replaceChildren(cc.el);
  }
  rc.chip(st.name ? `대상 데이터: ${st.name}` : '');
  rc.body.append(emptyState(list.length ? '분석하기 버튼을 클릭하여 데이터를 시각화하세요' : noDataText()));
  drawSet();
  el.append(h('div', { class: 'pg' }, pageHeader('candle', '시각화 분석', '다양한 차트와 그래프로 데이터를 시각적으로 분석합니다'),
    h('div', { class: 'pg-body stk-s' }, settingsCard('시각화 설정', [c1, c2], { width: 480, wide: true }), rc.el)));
}
