import { Draft } from '/assets/state.js'
import { Calibration, compatible, targets } from './calibration.js'
import { Focus } from './gaze.js'

const $ = id => document.getElementById(id)
const dictionaries = Object.fromEntries(['en','ur-PK'].map(id => [id,JSON.parse($(id).content.textContent)]))
const draft = new Draft()
const input = $('draft')
const field = $('field')
const set = (id,value) => {
  if ($(id).textContent !== value) $(id).textContent = value
}

export function createWriter(copy, getSession, stop) {
  let mode = 'type', paused = false, calibration, focus, geometry, path = [], choices = []
  let started, last, summary = ''
  const words = () => dictionaries[draft.locale]
  const onScreen = () => !$('station').hidden
  const layout = () => {
    const rect = field.getBoundingClientRect()
    return [rect.x,rect.y,rect.width,rect.height,devicePixelRatio,window.visualViewport?.scale].join(',')
  }
  const isGaze = () => ['look','dwell','aim','checked'].includes(mode)
  const isTyping = () => ['scan','dwell','aim'].includes(mode)
  const item = (label,run) => ({label,run})

  function reflect(caret = draft.text.length) {
    if (input.value !== draft.text) input.value = draft.text
    input.setSelectionRange(caret,caret)
    input.scrollTop = input.scrollHeight
    $('undo').disabled = !draft.history.length
    $('show').disabled = !draft.text.trim()
  }
  function insert(s,phrase = false) {
    reflect(draft.insert(s,input.selectionStart,input.selectionEnd,phrase))
  }
  function list(items) {
    path.push(items)
  }
  function menu() {
    const w = words()
    const keys = s => Array.from(s, c => item(c,() => insert(c)))
    const edit = [
      item(w.space,() => insert(' ')),
      item(w.back,() => reflect(draft.backspace(input.selectionStart,input.selectionEnd))),
      item(w.undo,() => { draft.undo(); reflect() }),
      item(copy('pause'),pause),
      item(copy('home'),() => { path = [] }),
      item(copy('stop'),() => stop())
    ]
    if (!path.length) return [
      item(copy('letters'),() => list(keys(w.letters))),
      item(w.phrases,() => list(Object.entries(w.groups).map(([key,group]) =>
        item(w[key],() => list(Object.values(group).map(p =>
          item(p,() => insert(p,true)))))))),
      item('0–9  ' + w.marks.slice(0,3),() => list(keys('0123456789'+w.marks))),
      item(w.edit,() => list(edit))
    ]
    const rows = path.at(-1)
    const result = []
    if (rows.length <= 3) result.push(...rows)
    else {
      for (let i=0;i<3;i++) {
        const slice = rows.slice(Math.floor(i*rows.length/3),Math.floor((i+1)*rows.length/3))
        const label = slice.length === 1 ? slice[0].label : slice[0].label+' … '+slice.at(-1).label
        result.push(slice.length === 1 ? slice[0] : item(label,() => list(slice)))
      }
    }
    while (result.length < 3) result.push(item(w.space,() => insert(' ')))
    result.push(item(copy('back'),() => path.pop()))
    return result
  }

  function highlight(zone, fraction = 0) {
    for (const [i,button] of [...$('choices').children].entries()) {
      button.classList.toggle('target',zone === i)
      button.querySelector('progress').value = i === zone ? fraction : 0
    }
  }
  function draw() {
    choices = menu()
    $('choices').replaceChildren()
    choices.forEach(({label},i) => {
      const b = document.createElement('button')
      b.className = 'outlined'
      b.dir = 'auto'
      b.textContent = label
      const bar = document.createElement('progress')
      bar.max = 1
      bar.value = 0
      bar.setAttribute('aria-hidden','true')
      b.append(bar)
      b.onclick = () => {
        if (isTyping() && !paused) pause()
        select(i)
        $('choices').children[i]?.focus({preventScroll:true})
      }
      $('choices').append(b)
    })
  }
  function select(i) {
    const previous = draft.revision
    choices[i].run()
    if (!onScreen()) return
    if (previous !== draft.revision) path = []
    draw()
    if (isTyping() && !paused) arm()
  }
  function arm() {
    focus = new Focus(mode,Number($('pace').value)*1000)
    started = performance.now()
    highlight(null)
    $('center').hidden = mode === 'scan'
    set('guide',copy(mode === 'scan' ? 'scanHint' : 'release'))
  }
  function pause() {
    if (paused || !(isTyping() || mode === 'look')) return
    paused = true
    focus = null
    calibration?.resetWindow()
    highlight(null)
    $('dot').hidden = $('center').hidden = true
    set('pause',copy('resume'))
    set('guide',copy('paused'))
  }
  function target() {
    const i = calibration.rows.length
    $('dot').hidden = false
    $('dot').dataset.point = String(i)
    set('guide',copy(i < 5 ? 'fixate' : 'validate') + ' · ' + (i+1) + ' / ' + targets.length)
    $('repeat').disabled = i === 0
  }
  function render() {
    const blink = getSession()?.practice?.stage === 'practice'
    const checked = mode === 'checked'
    set('mode',copy(mode))
    set('pause',copy(paused ? 'resume' : 'pause'))
    $('pause').hidden = !(isTyping() || mode === 'look')
    $('repeat').hidden = mode !== 'look'
    $('dot').hidden = mode !== 'look' || paused
    $('choices').hidden = mode === 'look'
    $('editor').classList.toggle('conceal',mode === 'look')
    $('cycle').hidden = !blink || mode === 'scan'
    $('dwell').hidden = !checked
    $('aim').hidden = !checked || !blink
    $('center').hidden = true
    input.placeholder = words().placeholder
    draw()
    reflect()
    if (mode === 'look') target()
    else if (checked) set('guide',summary)
    else if (isTyping()) arm()
    else set('guide',copy('manualHint'))
  }

  function enter(next) {
    mode = next
    paused = false
    focus = null
    path = []
    last = null
    if (mode === 'look') {
      calibration = new Calibration()
      started = performance.now()
    }
    $('setup').hidden = true
    $('station').hidden = false
    document.body.classList.add('writing')
    render()
    window.scrollTo(0,0)
    if (mode === 'look') geometry = layout()
    $('exit').focus({preventScroll:true})
  }
  function leave() {
    calibration = focus = null
    path = []
    mode = 'type'
    paused = false
    summary = ''
    set('guide','')
    $('station').hidden = true
    $('setup').hidden = false
    document.body.classList.remove('writing')
    $('reading').close()
    set('literal','')
  }
  function fail() {
    leave()
    stop('retry')
  }
  function observe(data, blink) {
    if (!onScreen() || mode === 'type') return
    const {time,eyes,pose,gaze} = data
    if (!eyes || !Number.isFinite(time) || (last != null && (time-last > 180 || time <= last)) ||
        performance.now()-time > 250) return fail()
    last = time
    if (isGaze() && (layout() !== geometry || (calibration.base && !compatible(calibration.base,pose)))) return fail()
    if (paused || time < started) return
    if (mode === 'look') {
      const result = calibration.observe(data)
      if (result === 'lost' || result === 'failed') return fail()
      if (result === 'next') target()
      if (result === 'passed') {
        const m = calibration.model.metrics
        const pct = x => Math.round(x*100)+'%'
        summary = copy('passed')+' · '+copy('median')+' '+pct(m.median)+' · '+copy('worst')+' '+pct(m.worst)+
          ' · '+copy('bias')+' '+m.bias.map(pct).join(' / ')+' · '+copy('drop')+' '+pct(calibration.dropped/calibration.total)+
          ' · '+Math.round((time-started)/1000)+' '+copy('seconds')
        enter('checked')
      }
      return
    }
    if (!focus) return
    const p = getSession()?.practice
    const open = eyes.every((x,i) => p?.base ? x/p.base[i] >= .75 && x/p.base[i] < 1.6 : x >= .12)
    const model = calibration?.model
    const point = model && gaze?.length === 2 && gaze.every(Number.isFinite) ? model.predict(gaze) : null
    const chosen = focus.update(time,point,model?.margin,open,p?.closedAt != null,blink)
    if (focus.invalid) return fail()
    if (chosen !== null) return select(chosen)
    highlight(focus.zone,focus.progress)
    const hint = !focus.released ? 'release' : mode+'Hint'
    set('guide',copy(hint))
    $('center').hidden = focus.released
  }

  $('manual').onclick = () => enter('type')
  $('scan').onclick = $('cycle').onclick = () => enter('scan')
  $('look').onclick = () => enter('look')
  $('dwell').onclick = () => enter('dwell')
  $('aim').onclick = () => enter('aim')
  $('exit').onclick = () => { leave(); $('manual').focus() }
  $('repeat').onclick = () => {
    calibration.repeat()
    if (!paused) target()
  }
  $('pause').onclick = () => {
    if (!paused) return pause()
    paused = false
    render()
  }
  $('pace').onchange = () => { if (isTyping()) pause() }
  input.onfocus = pause
  input.oninput = () => {
    pause()
    draft.edit(input.value)
    $('undo').disabled = !draft.history.length
    $('show').disabled = !draft.text.trim()
  }
  $('undo').onclick = () => { pause(); draft.undo(); reflect() }
  $('show').onclick = () => {
    pause()
    set('literal',draft.text)
    $('reading').showModal()
  }
  $('close').onclick = () => $('reading').close()
  $('reading').onclose = () => set('literal','')
  window.addEventListener('pagehide',() => { draft.erase(); reflect(); leave() })
  window.addEventListener('blur',pause)
  return {
    enter, leave, observe,
    language(locale) {
      draft.switchLanguage(locale)
      if (onScreen()) {
        if (isGaze()) leave()
        else { enter('type') }
      }
    }
  }
}
