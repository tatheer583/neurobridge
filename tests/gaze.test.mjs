import { test } from 'node:test'
import assert from 'node:assert/strict'
import { targets, fit, Calibration, compatible } from '../communicator/workspace/vision/calibration.js'
import { Focus, zoneAt } from '../communicator/workspace/vision/gaze.js'

const iris = ([x,y]) => [.08-.2*x,.12*y-.07]
const pose = [.5,.4,.3,0,.5]

test('separate validation points reject an ambiguous map, drift and shifted validation', () => {
  const rows = targets.map(iris)
  const model = fit(rows)
  assert(model.metrics.worst < .01)
  assert.equal(zoneAt(model.predict(iris([.75,.25])),model.margin),1)
  assert.equal(zoneAt([.55,.8],model.margin),null)
  assert.equal(zoneAt([.9,1.2],model.margin),null)
  assert.equal(fit(rows.map(() => [0,0])),null)
  assert.equal(fit(rows.map(([x]) => [x,x])),null)
  rows[8] = rows[3]
  assert.equal(fit(rows),null)
  assert(!compatible(pose,[.6,.4,.3,0,.5]))
})

test('fixations require continuous stable data and support a repeat', () => {
  const session = new Calibration()
  let t = 0
  function feed(n, i, eyes = [.25,.26]) {
    let result
    for (let j=0;j<n;j++) result = session.observe({time:t+=50,gaze:iris(targets[i]),eyes,pose})
    return result
  }
  feed(24,0)
  feed(1,0,[.01,.02])
  assert.equal(feed(10,0),'waiting')
  assert.equal(feed(16,0),'next')
  session.repeat()
  assert.equal(session.rows.length,0)
  for (let i=0;i<10;i++) assert.equal(feed(26,i),i===9?'passed':'next')
  assert(session.model.metrics.median < .01)
})

test('dwell requires neutral release and continuous in-zone observations', () => {
  const focus = new Focus('dwell',600)
  const hits = []
  let t = 0
  const feed = (n,point,open=true) => {
    for (let j=0;j<n;j++) {
      const hit = focus.update(t+=50, point,.1,open,false,false)
      if (hit !== null) hits.push(hit)
    }
  }
  feed(25,targets[1])
  feed(8,targets[0])
  feed(10,targets[1])
  feed(1,targets[1],false)
  feed(10,targets[1])
  assert.deepEqual(hits,[])
  feed(35,targets[1])
  feed(25,targets[2])
  assert.deepEqual(hits,[0])
  feed(8,targets[0])
  feed(16,targets[2])
  assert.deepEqual(hits,[0,1])
})

test('blink locks the prior focus, rejects shifted reopening and freezes scanning', () => {
  for (const mode of ['aim','scan']) {
    const f = new Focus(mode,1200)
    let t = 0
    const step = (i,open=true,closed=false,blink=false) => f.update(t+=50,targets[i],.08,open,closed,blink)
    for (let j=0;j<8;j++) step(0)
    for (let j=0;j<14;j++) step(1)
    for (let j=0;j<10;j++) step(0,false,true)
    step(2,true,true)
    assert.equal(step(1,true,false,true),mode === 'aim' ? null : 0)
    f.update(t+220,targets[1],.08,true,false,true)
    assert(f.invalid)
  }
})
