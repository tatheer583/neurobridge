// Only Chromium's generated video pattern is used. No physical camera or participant data.
const { chromium } = require('playwright-core')
const assert = require('node:assert/strict')
const { spawn } = require('node:child_process')
const { setTimeout: delay } = require('node:timers/promises')
const python = process.env.NB_TEST_PYTHON || (process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')
const base = 'http://127.0.0.1:18849'

// Send deterministic worker observations through the normal UI. The browser camera is still fake.
function observations() {
  let time = 100
  performance.now = () => time
  HTMLVideoElement.prototype.requestVideoFrameCallback = () => 1
  window.Worker = class {
    constructor() {
      window.worker = this
      queueMicrotask(() => this.onmessage({data:{ready:true}}))
    }
    terminate() { this.ended = true }
  }
  window.framesFor = (n,x=.5,y=.5,closed=false) => {
    for (let i=0;i<n;i++) {
      if (worker.ended) throw Error('Unexpected camera shutdown: '+document.getElementById('instruction').textContent)
      worker.onmessage({data:{time:time+=50,eyes:closed?[.02,.02]:[.3,.3],
        gaze:[.08-.2*x,.12*y-.07], pose:[.5,.4,.3,0,.5]}})
    }
  }
  window.longBlink = (n=10,x=.5,y=.5) => {
    framesFor(26,x,y)
    framesFor(n,x,y,true)
    framesFor(5,x,y)
  }
  window.fixations = () => {
    for (const [x,y] of [[.5,.5],[.2,.2],[.8,.2],[.8,.8],[.2,.8],
                          [.75,.25],[.25,.75],[.5,.5],[.25,.25],[.75,.75]]) framesFor(26,x,y)
  }
}

async function check() {
  const server = spawn(python, ['-m','communicator.cli','assist','--port','18849'],
    {windowsHide:true, stdio:'inherit'})
  let browser
  try {
    for (let i = 0; i < 80; i++) {
      if (server.exitCode !== null) throw Error('Server failed')
      if ((await fetch(base + '/vision').catch(() => null))?.ok) break
      await delay(250)
    }
    browser = await chromium.launch({channel:'chrome', headless:true,
      args:['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']})
    const page = await browser.newPage()
    const requests = [], errors = []
    page.context().on('request', r => requests.push([r.url(),r.method()]))
    page.on('pageerror', e => errors.push(e.message))
    page.on('console', m => { if (m.type() === 'error') console.log(m.text()) })
    await page.addInitScript({path: require.resolve('axe-core/axe.min.js')})
    await page.addInitScript(() => {
      const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
      window.calls = []
      navigator.mediaDevices.getUserMedia = async params => {
        window.calls.push(params)
        if (window.deny) throw new Error('Denied')
        const stream = await original(params)
        window.track = stream.getVideoTracks()[0]
        if (window.pending) await new Promise(resolve => { window.release = resolve })
        return stream
      }
    })
    await page.goto(base+'/vision')
    const get = id => page.locator('#'+id)
    const waitFor = text => page.getByText(text, {exact:false}).first().waitFor({timeout:18000})
    assert.equal(await page.evaluate(() => calls.length),0)
    const audit = () => page.evaluate(async () => (await axe.run(document, {
      runOnly:{type:'tag', values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}
    })).violations.map(v=>v.id))
    assert.deepEqual(await audit(),[])
    await get('language').click()
    assert.equal(await page.getAttribute('html','dir'),'rtl')
    await page.setViewportSize({width:360,height:780})
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    assert.deepEqual(await audit(),[])
    await get('language').click()
    await page.setViewportSize({width:1152,height:780})
    await page.screenshot({path:'build/phase4.png'})
    await get('start').click()
    await waitFor('Camera on')
    await delay(2200)
    assert.equal(await get('indicator').textContent(),'Camera on')
    assert(await get('calibrate').isDisabled())
    await get('manual').click()
    await delay(2100)
    assert.equal(await get('indicator').textContent(),'Camera on')
    await get('exit').click()
    assert.equal(await page.evaluate(() => calls[0].audio),false)
    await page.keyboard.press('Escape')
    assert.equal(await page.evaluate(() => track.readyState),'ended')
    await page.evaluate(() => { window.deny = true })
    await get('start').click()
    await waitFor('permission declined')
    await page.evaluate(() => { window.deny = false; window.pending = true })
    await get('start').click()
    await page.waitForFunction(() => window.release)
    await get('stop').click()
    await page.evaluate(() => window.release())
    await page.waitForFunction(() => track.readyState === 'ended')
    assert.equal(await get('indicator').textContent(),'Camera off')
    await page.addInitScript(observations)
    await page.reload()
    await get('manual').click()
    await get('draft').fill('0')
    await get('language').click()
    assert.equal(await get('draft').inputValue(),'0')
    await page.setViewportSize({width:360,height:780})
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.screenshot({path:'build/phase4-urdu.png'})
    assert(await page.evaluate(() => document.getElementById('undo').getBoundingClientRect().top >=
      document.getElementById('exit').getBoundingClientRect().bottom))
    assert.deepEqual(await audit(),[])
    await get('language').click()
    await get('exit').click()
    await page.setViewportSize({width:1152,height:780})
    await get('start').click()
    await waitFor('Camera on')
    await page.evaluate(() => framesFor(2))
    await get('calibrate').click()
    await page.evaluate(() => {
      framesFor(26)
      for (const duration of [2,3,10,11,2,10,10]) longBlink(duration)
    })
    await get('scan').click()
    await page.evaluate(() => { for (let i=0;i<4;i++) longBlink() })
    assert.equal(await get('draft').inputValue(),'0A')
    await get('pause').click()
    await page.evaluate(() => longBlink())
    assert.equal(await get('draft').inputValue(),'0A')
    await get('undo').click()
    assert.equal(await get('draft').inputValue(),'0')
    await get('exit').click()
    await get('look').click()
    await page.evaluate(() => fixations())
    assert(await get('aim').isVisible(),await get('instruction').innerText())
    await get('aim').click()
    await page.evaluate(() => {
      for (let i=0;i<4;i++) { framesFor(10); longBlink(10,.2,.2) }
    })
    assert.equal(await get('draft').inputValue(),'0A')
    await get('exit').click()
    await get('look').click()
    await page.evaluate(() => fixations())
    await get('dwell').click()
    await page.evaluate(() => {
      for (let i=0;i<4;i++) { framesFor(10); framesFor(45,.2,.2) }
      framesFor(10)
      framesFor(15,.75,.25)
    })
    await page.screenshot({path:'build/phase4-dwell.png'})
    assert.equal(await get('draft').inputValue(),'0AA')
    assert.deepEqual(await audit(),[])
    await page.evaluate(() => worker.onmessage({data:{time:performance.now()+50,eyes:null}}))
    assert.equal(await get('indicator').textContent(),'Camera off')
    assert.equal(await page.evaluate(() => track.readyState),'ended')
    await get('manual').click()
    assert.equal(await get('draft').inputValue(),'0AA')
    assert(requests.every(([url,method]) => url.startsWith(base+'/') && method === 'GET'))
    assert.deepEqual(errors,[])
    console.log('PASS local model, synthetic camera, permissions, English/Urdu, scan, gaze, blink, dwell, undo and loss')
  } finally {
    await browser?.close()
    server.kill()
  }
}
check().catch(e => { console.error(e); process.exitCode = 1 })
