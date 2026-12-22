// 학습 전용 워커: 화면이 멈추지 않게 learn.js를 별도 스레드에서 돌린다.
// 워커에는 import map이 적용되지 않으므로, 이 파일을 부를 때 붙은 버전 쿼리(?v=)를 그대로 이어 쓴다.
const ready = import('./learn.js' + self.location.search);
self.onmessage = async ({ data: { id, job } }) => {
  try {
    const { runJob } = await ready; let last = 0;
    const out = await runJob(job, async f => { const t = Date.now(); if (t - last > 120) { last = t; self.postMessage({ id, progress: f }); } });
    self.postMessage({ id, out });
  } catch (e) { self.postMessage({ id, error: { code: e.code || 'fail', message: e.message } }); }
};
