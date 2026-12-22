// 채점·시간 계산 (순수 함수)
export const DURATION_MS = 60 * 60 * 1000;

export function normalizeNumber(s) {
  if (s === null || s === undefined) return null;
  const t = String(s).trim()
    .replace(/[０-９．－＋，]/g, c => String.fromCharCode(c.charCodeAt(0) - 0xFEE0))
    .replace(/[,\s]/g, '');
  if (!/^[-+]?(\d+\.?\d*|\.\d+)$/.test(t)) return null;
  return Number(t);
}

// 주관식: 대소문자·공백·쉼표 구분 무시, 숫자 뒤 단위(개·행·열·명·건) 무시 — '6747, 15' = '6747 15' = '6747행, 15열'
const normText = s => String(s).normalize('NFKC').trim().toLowerCase().split(/[\s,]+/).filter(Boolean)
  .map(t => t.replace(/^([-+]?[\d.]+)(개|행|열|명|건)$/, '$1')).join(',');

export function gradeAnswer(q, ans) {
  if (ans === null || ans === undefined || String(ans).trim() === '') return false;
  if (q.type === 'choice') return Number(ans) === Number(q.answer);
  if (q.type === 'number') {
    const v = normalizeNumber(ans);
    return v !== null && Math.abs(v - Number(q.answer)) <= (q.tol ?? 0) + 1e-9;
  }
  return [q.answer, ...(q.accept || [])].some(a => normText(a) === normText(ans));
}

export function score(questions, answers) {
  let total = 0, max = 0;
  const per = questions.map(q => {
    const ok = gradeAnswer(q, answers[q.id]);
    max += q.points; if (ok) total += q.points;
    return { id: q.id, ok };
  });
  return { total, max, per, pass: total >= max * 0.8 };
}

export function timeLeft(startedAt, now, duration = DURATION_MS) {
  return Math.max(0, startedAt + duration - now);
}

export function fmtClock(ms) {
  const s = Math.ceil(ms / 1000), m = Math.floor(s / 60);
  return `${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}
