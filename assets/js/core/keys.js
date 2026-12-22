// 학습 설정 → 사전계산 결과 조회 키 (tools/precompute.py ml_key/dl_key 와 바이트 단위 동일)
const byStr = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

export function mlKey(c) {
  return JSON.stringify(['ml', c.sig, c.out, c.dtype, [...c.inputs].sort(byStr),
    Number(c.ratio).toFixed(2), c.cv, c.folds, c.imbalance, c.outlier === '포함' ? '포함' : `제외@${Number(c.outlierPct ?? 0.01).toFixed(2)}`]);
}

export function dlKey(c) {
  const o = c.outCfg;
  const enc = Object.entries(c.encoders).filter(([k]) => c.inputs.includes(k)).sort((a, b) => byStr(a[0], b[0]));
  return JSON.stringify(['dl', c.sig, c.out, c.outType, [...c.inputs].sort(byStr),
    [o.activation, o.fcLayers, o.fcSize, Number(o.dropout).toFixed(2)], enc,
    c.epochs, c.batch, c.earlyStop, c.optimizer, Number(c.lr).toFixed(4)]);
}
