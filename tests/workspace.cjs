// Browser integration for the local-only workspace. Run with node tests/workspace.cjs.
const assert = require('node:assert/strict')
const { spawn } = require('node:child_process')
const { chromium } = require('playwright-core')
const { setTimeout: delay } = require('node:timers/promises')
const python = process.env.NB_TEST_PYTHON || (process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')
const port = '18848'
const base = 'http://127.0.0.1:' + port

async function audit(page, view) {
  const failures = await page.evaluate(async () => {
    const result = await window.axe.run(document, {
      runOnly: {type:'tag', values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}
    })
    return result.violations.map(issue => [issue.id, issue.nodes.map(n => n.target)])
  })
  assert.deepEqual(failures, [], view + ' has accessibility violations ' + JSON.stringify(failures))
}

// Exercise voice discovery deterministically without playing sounds or calling any service.
function voiceFixture() {
  const engine = new EventTarget()
  engine.voices = [
    {name:'English', voiceURI:'a', lang:'en-US', localService:true},
    {name:'Remote', voiceURI:'b', lang:'ur-PK', localService:false},
    {name:'Other region', voiceURI:'c', lang:'ur-IN', localService:true},
  ]
  engine.getVoices = () => engine.voices
  engine.spoken = []
  engine.speak = u => engine.spoken.push(u)
  engine.cancel = () => { engine.stops = (engine.stops || 0) + 1 }
  Object.defineProperty(window, 'speechSynthesis', {value:engine})
  window.SpeechSynthesisUtterance = class { constructor(text) { this.text = text } }
}

async function check() {
  const server = spawn(python, ['-m', 'communicator.cli', 'assist', '--port', port],
    {windowsHide:true, stdio:'inherit'})
  let browser
  try {
    for (let i = 0; i < 80; i++) {
      if (server.exitCode !== null) throw Error('Workspace server startup failed')
      if ((await fetch(base + '/api/v2/capabilities').catch(() => null))?.ok) break
      await delay(250)
    }
    browser = await chromium.launch({channel:'chrome', headless:true})
    const page = await browser.newPage({viewport:{width:1280,height:900}})
    await page.addInitScript(voiceFixture)
    await page.addInitScript({path:require.resolve('axe-core/axe.min.js')})
    const errors = [], network = []
    page.setDefaultTimeout(3500)
    page.on('pageerror', e => errors.push(e.message))
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
    page.on('request', r => network.push(r.url()))
    await page.goto(base + '/communicate')
    assert(network.every(url => url.startsWith(base + '/')))
    assert.equal(await page.locator('#workspace').isVisible(), true)
    await audit(page, 'English workspace')
    network.length = 0
    await page.context().setOffline(true)
    const value = () => page.inputValue('#draft')
    const click = selector => page.click(selector)
    const space = () => page.keyboard.press('Space')
    const esc = () => page.keyboard.press('Escape')
    const phrase = (id) => click('[data-tone="' + id + '"]')
    const fit = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))

    // The offline demonstration from the Phase 1 plan, plus native editing.
    await phrase('pause')
    assert.equal(await value(), 'I need a break')
    await click('#undo')
    assert.equal(await value(), '')
    await phrase('water')
    await click('#show')
    assert.equal(await page.innerText('#literal'), 'I need water')
    await audit(page, 'Reading view')
    await esc()
    assert.equal(await page.evaluate(() => document.activeElement.id), 'show')
    await click('#clear')
    await click('#undo')
    assert.equal(await value(), 'I need water')
    await page.fill('#draft','A0B')
    await page.locator('#draft').evaluate(el => el.setSelectionRange(1, 2))
    await click('#keyboard')
    await page.locator('#tiles').getByText('C', {exact:true}).click()
    assert.equal(await value(), 'ACB')
    await click('#undo')
    assert.equal(await value(), 'A0B')
    await page.fill('#draft','X👩‍💻')
    await click('#back')
    assert.equal(await value(), 'X')
    await click('#clear')
    await page.locator('#tiles').getByText('0', {exact:true}).click()
    await click('#keyboard')
    await click('#speak')
    await page.fill('#draft','John 0')
    assert.equal(await page.evaluate(() => speechSynthesis.stops), 1)
    await click('#urdu')
    assert.equal(await page.getAttribute('html','dir'), 'rtl')
    await audit(page, 'Urdu workspace')
    await phrase('pause')
    assert.equal(await value(), 'John 0 مجھے وقفہ چاہیے')
    assert(await page.isDisabled('#speak'))
    assert(await page.innerText('#voice-status'))
    await page.evaluate(() => {
      speechSynthesis.voices.push({name:'Local', voiceURI:'d', lang:'ur_PK', localService:true})
      speechSynthesis.dispatchEvent(new Event('voiceschanged'))
    })
    await click('#speak')
    const last = await page.evaluate(() => speechSynthesis.spoken.at(-1))
    assert.equal(last.voice.voiceURI, 'd')
    assert.equal(last.text, await value())
    await click('#speak')
    await page.evaluate(() => speechSynthesis.spoken.at(-1).onerror())
    assert.equal(await page.innerText('#status'), '')
    await click('#save')
    assert(await page.locator('#review [data-dismiss]').evaluate(el => document.activeElement === el))
    await audit(page, 'Save confirmation')
    await esc()
    await click('#saved')
    assert.equal(await page.locator('#tiles .tile').count(), 0)
    await click('#save')
    await click('#confirm')
    await click('#clear')
    await click('.saved-tile .tile')
    assert.equal(await value(), 'John 0 مجھے وقفہ چاہیے')
    await click('#english')
    assert.equal(await page.locator('#tiles .tile').count(), 0)
    await click('#essential')
    await page.fill('#draft', '<div>0</div>')
    await click('#show')
    assert.equal(await page.textContent('#literal'), '<div>0</div>')
    assert.equal(await page.locator('#literal div').count(), 0)
    await esc()
    await click('#settings')
    await audit(page, 'Settings')
    await click('#large')
    await click('#contrast')
    await click('#erase')
    await click('#review [data-dismiss]')
    assert.equal(await value(), '<div>0</div>')
    await click('#erase')
    await click('#confirm')
    assert.equal(await value(), '')
    assert(await page.isDisabled('#undo'))
    await page.focus('#draft')
    await page.keyboard.press('Control+z')
    assert.equal(await value(), '')
    await click('#urdu')
    await click('#saved')
    assert.equal(await page.locator('#tiles .tile').count(), 0)
    await click('#essential')
    await page.setViewportSize({width:320,height:710})
    await page.fill('#draft', 'A long local message. '.repeat(100))
    await click('#show')
    assert(await page.isVisible('#next'))
    await click('#next')
    assert(await page.locator('#literal').evaluate(el => el.scrollTop > 0))
    await esc()
    await click('#clear')
    for (const lang of ['#urdu','#english']) {
      await click(lang)
      await fit()
      await click('#keyboard')
      await fit()
      await click('#keyboard')
      await click('#settings')
      await fit()
      await page.locator('#preferences [data-dismiss]').click()
    }
    await page.emulateMedia({forcedColors:'active', reducedMotion:'reduce'})
    await page.setViewportSize({width:1060,height:880})
    await page.clock.install()
    await click('#scan')
    assert.equal(await page.locator('.scan-target').getAttribute('data-row'), '1')
    await space()
    assert.equal(await page.locator('.scan-target').textContent(), 'Yes')
    await page.keyboard.down('Space')
    await page.keyboard.down('Space')
    await page.keyboard.up('Space')
    assert.equal(await value(), 'Yes')
    async function select(selector) {
      for (let i=0; i<18; i++) {
        if (await page.locator(selector + '.scan-target').count()) return space()
        await page.clock.fastForward(1600)
      }
      throw Error('Unable to scan ' + selector)
    }
    await select('[data-group="actions"]')
    await select('#show')
    assert.equal(await page.innerText('#literal'), 'Yes')
    await select('#reading [data-dismiss]')
    await select('[data-group="preferences"]')
    await select('#settings')
    await select('#erase')
    await select('#review [data-dismiss]')
    assert.equal(await value(), 'Yes')
    await select('#preferences [data-dismiss]')
    await esc()
    assert.equal(await page.locator('.scan-target').count(), 0)
    assert.equal(await page.getAttribute('#scan', 'aria-pressed'), 'false')
    await click('#scan')
    await page.evaluate(() => window.dispatchEvent(new Event('blur')))
    assert.equal(await page.locator('.scan-target').count(), 0)
    assert.deepEqual(network, [])
    assert.deepEqual(errors, [])
    assert(await page.evaluate(() => !localStorage.length && !sessionStorage.length))
    await page.context().setOffline(false)
    await page.reload()
    assert.equal(await value(), '')
    console.log('PASS local workspace, offline editing, Urdu, voice policy, erase, reflow and switch access')
  } finally {
    await browser?.close()
    server.kill()
  }
}
check().catch(error => { console.error(error); process.exitCode = 1 })
