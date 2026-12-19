import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Practice } from '../communicator/workspace/vision/blink.js'

function practice() {
  const p = new Practice()
  let t = 0
  function frames(n, eyes = [.3,.28]) {
    for (let i=0; i<n; i++) p.update(t+=50,eyes)
  }
  function blink(length) {
    frames(26)
    frames(length,[.03,.02])
    frames(5)
  }
  frames(26)
  assert.equal(p.stage,'ordinary')
  blink(2)
  blink(3)
  assert.equal(p.stage,'deliberate')
  return {p,frames,blink}
}

function validated() {
  const run = practice()
  run.blink(10)
  run.blink(11)
  assert.equal(run.p.stage,'check')
  run.blink(2)
  run.blink(10)
  assert.equal(run.p.stage,'practice')
  return run
}

test('independent practice blinks, stable reopening, cooldown and short blink rejection', () => {
  const {p,frames,blink} = validated()
  blink(2)
  assert.equal(p.count,0)
  frames(26)
  frames(10,[.03,.02])
  frames(2)
  assert.equal(p.count,0)
  frames(4)
  frames(8,[.02,.02])
  frames(15)
  assert.equal(p.count,1)
  blink(10)
  assert.equal(p.count,2)
})

test('overlap and missed held-out examples disable counting', () => {
  const {p,blink} = practice()
  blink(4)
  blink(5)
  assert.equal(p.stage,'retry')
  const check = practice()
  check.blink(11)
  check.blink(10)
  check.blink(10)
  assert.equal(check.p.stage,'retry')
})

test('no action after a sustained closure, lost tracking or a stale sample', () => {
  for (const issue of ['stall','missing','long','backwards','interrupted']) {
    const {p,frames,blink} = validated()
    frames(26)
    frames(10,[.02,.02])
    if (issue === 'stall') p.update(p.last + 200,[.3,.28])
    if (issue === 'backwards') p.update(p.last,[.3,.28])
    if (issue === 'missing') frames(1,null)
    if (issue === 'long') frames(22,[.02,.02])
    if (issue === 'interrupted') {
      frames(2)
      frames(1,[.03,.02])
    }
    blink(10)
    assert.equal(p.stage,'retry')
    assert.equal(p.count,0)
  }
})
