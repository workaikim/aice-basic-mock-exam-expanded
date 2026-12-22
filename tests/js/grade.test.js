import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalizeNumber, gradeAnswer, score, timeLeft, fmtClock } from '../../assets/js/core/grade.js';

test('숫자 정규화: 공백·쉼표·전각', () => {
  assert.equal(normalizeNumber(' 4,000 '), 4000);
  assert.equal(normalizeNumber('４０．１５'), 40.15);
  assert.equal(normalizeNumber('－0.5'), -0.5);
  assert.equal(normalizeNumber('abc'), null);
  assert.equal(normalizeNumber(''), null);
});

test('문항 유형별 채점', () => {
  assert.ok(gradeAnswer({ type: 'choice', answer: 3 }, '3'));
  assert.ok(!gradeAnswer({ type: 'choice', answer: 3 }, 2));
  assert.ok(gradeAnswer({ type: 'number', answer: 40.15, tol: 0.011 }, '40.16'));
  assert.ok(!gradeAnswer({ type: 'number', answer: 40.15, tol: 0.011 }, '40.2'));
  assert.ok(gradeAnswer({ type: 'text', answer: 'torque_nm_IM' }, ' Torque_nm_im '));
  assert.ok(gradeAnswer({ type: 'text', answer: 'A', accept: ['a'] }, 'a'));
  assert.ok(!gradeAnswer({ type: 'number', answer: 1 }, undefined));
});

test('총점·합격', () => {
  const qs = [{ id: 'q1', type: 'choice', answer: 1, points: 60 }, { id: 'q2', type: 'choice', answer: 2, points: 40 }];
  const r = score(qs, { q1: 1, q2: 1 });
  assert.equal(r.total, 60); assert.equal(r.pass, false);
  assert.equal(score(qs, { q1: 1, q2: 2 }).pass, true);
});

test('남은 시간: 만료 시 0, 시계 형식', () => {
  assert.equal(timeLeft(0, 3600_001), 0);
  assert.equal(timeLeft(1000, 1000), 3600_000);
  assert.equal(fmtClock(3600_000), '60:00');
  assert.equal(fmtClock(61_000), '01:01');
});
