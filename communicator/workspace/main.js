import { Draft } from './state.js'
import { label, icon } from './icons.js'
import { setupScan } from './access.js'
import { createReview } from './review.js'
import { LocalSpeech } from './speech.js'

const $ = id => document.getElementById(id)
const languages = Object.fromEntries(['en', 'ur-PK'].map(id =>
  [id, JSON.parse($(id).content.textContent)]))
const draft = new Draft()
const words = () => languages[draft.locale]
const review = createReview($('review'), draft)
const speech = new LocalSpeech(renderVoice, () => notify(words().voiceError))
const scan = setupScan($, words, describe)
let category = 'essential'
let keyboard = false
let lower = false
let pace = 1.6
let composing = false
const saved = () => draft.saved[draft.locale]
const pressed = (node, yes) => node.setAttribute('aria-pressed', String(yes))
const notify = text => { $('status').textContent = text }

function describe(node) {
  if (node.dataset.group) {
    const group = node.dataset.group
    if (group === 'row') return words().row + ' ' + node.dataset.row + ' · ' +
      [...node.querySelectorAll('button')].map(b => b.textContent).join(' · ')
    return words()[group]
  }
  const state = node.getAttribute('aria-pressed')
  const name = node.getAttribute('aria-label') || node.textContent
  return state == null ? name : name + ' · ' + (state === 'true' ? words().on : words().off)
}

function renderVoice() {
  const voice = speech.voice(draft.locale)
  const playing = Boolean(speech.saying)
  $('voice-status').textContent = playing ? words().speaking : voice ? '' : words().noVoice
  $('voice-name').textContent = voice ? voice.name + ' · ' + voice.lang : words().noVoice
  $('voice-next').hidden = speech.options(draft.locale).length < 2
  $('speak').dataset.speaking = String(playing)
  $('stop-now').hidden = !playing
  $('speak').disabled = !playing && (!voice || !draft.text.trim())
  label($('speak'), playing ? words().stop : words().speak, playing ? 'stop' : 'speak')
}

function controls() {
  const end = Array.from(draft.text).slice(-24).join('')
  $('preview').textContent = draft.text === end ? end || words().message : '…' + end
  $('glance').querySelector('a').setAttribute('aria-label', words().skip)
  $('undo').disabled = !draft.history.length
  $('back').disabled = $('clear').disabled = !draft.text
  $('save').disabled = $('show').disabled = !draft.text.trim()
  renderVoice()
}

function invalidate() {
  speech.stop()
  review.cancel()
  if ($('reading').open) $('reading').close()
  $('literal').textContent = ''
  notify('')
}

function change(action) {
  invalidate()
  const caret = action()
  const field = $('draft')
  if (field.value !== draft.text) field.value = draft.text
  const offset = caret ?? draft.text.length
  field.setSelectionRange(offset, offset)
  field.scrollTop = field.scrollHeight
  controls()
}

function bindDraft() {
  const input = $('draft')
  observer?.disconnect()
  observer?.observe(input)
  input.oncompositionstart = () => { composing = true; invalidate() }
  input.oncompositionend = () => { composing = false; input.oninput() }
  input.oninput = () => {
    invalidate()
    if (!composing) draft.edit(input.value)
    controls()
  }
}

function insert(text, phrase = false) {
  const {selectionStart, selectionEnd} = $('draft')
  change(() => draft.insert(text, selectionStart, selectionEnd, phrase))
}

function backspace() {
  const {selectionStart, selectionEnd} = $('draft')
  change(() => draft.backspace(selectionStart, selectionEnd))
}

function button(text, callback, symbol) {
  const node = document.createElement('button')
  label(node, text, symbol)
  node.onclick = callback
  return node
}

function row(index) {
  const node = document.createElement('div')
  node.className = keyboard ? 'key-row' : 'tile-row'
  node.dataset.group = 'row'
  node.dataset.row = String(index)
  $('tiles').append(node)
  return node
}

function renderKeyboard() {
  const w = words()
  const letters = lower ? w.letters.toLowerCase() : w.letters
  let line = 1
  for (const keys of [letters, '0123456789', w.marks]) {
    const chars = Array.from(keys)
    const size = Math.ceil(chars.length / Math.ceil(chars.length / 10))
    for (let i = 0; i < chars.length; i += size) {
      const block = row(line++)
      for (const key of chars.slice(i, i + size)) block.append(button(key, () => insert(key)))
    }
  }
  const actions = row(line)
  if (draft.locale === 'en') {
    const toggle = button(lower ? w.caps : w.lower, () => {
      lower = !lower
      renderChoices()
      $('case').focus({preventScroll:true})
    })
    toggle.id = 'case'
    actions.append(toggle)
  }
  actions.append(button(w.space, () => insert(' ')), button(w.back, backspace, 'back'))
}

function renderChoices() {
  const w = words()
  $('choices-title').textContent = keyboard ? w.keyboard : w.quick
  label($('keyboard'), keyboard ? w.phrases : w.keyboard, keyboard ? 'talk' : 'keyboard')
  pressed($('keyboard'), keyboard)
  $('categories').hidden = keyboard
  $('categories').setAttribute('aria-label', w.categories)
  for (const b of $('categories').children) pressed(b, b.id === category)
  $('tiles').replaceChildren()
  $('tiles').classList.toggle('keys', keyboard)
  if (keyboard) return renderKeyboard()
  const personal = category === 'saved'
  const phrases = personal ? saved().map(text => ['star', text]) : Object.entries(w.groups[category])
  if (!phrases.length) {
    const message = document.createElement('p')
    message.textContent = w.none
    $('tiles').append(message)
  }
  let group
  phrases.forEach(([symbol,text], index) => {
    if (index % 3 === 0) group = row(index / 3 + 1)
    const tile = button(text, () => insert(text, true), symbol)
    tile.className = 'tile'
    tile.dataset.tone = symbol
    if (!personal) return group.append(tile)
    const box = document.createElement('div')
    box.className = 'saved-tile'
    tile.dir = 'auto'
    const remove = button('', () => {
      speech.stop()
      review.open(w.removeHint, text, w.remove, () => {
        saved().splice(index, 1)
        renderChoices()
        $('saved').focus()
        notify(w.removed)
      })
    }, 'trash')
    remove.className = 'danger'
    remove.setAttribute('aria-label', w.remove + ' · ' + text)
    box.append(tile, remove)
    group.append(box)
  })
}

function language(locale) {
  invalidate()
  draft.switchLanguage(locale)
  const w = words()
  document.documentElement.lang = locale
  document.documentElement.dir = locale === 'en' ? 'ltr' : 'rtl'
  document.title = 'NeuroBridge · ' + w.message
  pressed($('english'), locale === 'en')
  pressed($('urdu'), locale === 'ur-PK')
  for (const el of document.querySelectorAll('[data-label]')) label(el, w[el.dataset.label])
  if ($('scan').getAttribute('aria-pressed') === 'true') label($('scan'), w.stopScan)
  $('draft').placeholder = w.placeholder
  renderChoices()
  controls()
}

function erase() {
  scan.stop()
  invalidate()
  $('preferences').close()
  draft.erase()
  composing = false
  // Replace the field to discard the browser's native undo buffer too.
  const field = $('draft').cloneNode(false)
  field.value = ''
  $('draft').replaceWith(field)
  bindDraft()
  category = 'essential'
  keyboard = false
  lower = false
  renderChoices()
  controls()
}

function pageControls() {
  const literal = $('literal')
  $('pages').hidden = literal.scrollHeight <= literal.clientHeight + 1
  $('previous').disabled = literal.scrollTop < 1
  $('next').disabled = literal.scrollTop + literal.clientHeight >= literal.scrollHeight - 1
}

$('show').onclick = () => {
  if (!draft.text.trim()) return
  speech.stop()
  $('literal').textContent = draft.text
  $('reading').showModal()
  $('literal').scrollTop = 0
  pageControls()
}
$('literal').onscroll = pageControls
window.addEventListener('resize', () => { if ($('reading').open) pageControls() })
$('previous').onclick = () => { $('literal').scrollTop -= $('literal').clientHeight * .8 }
$('next').onclick = () => { $('literal').scrollTop += $('literal').clientHeight * .8 }
$('reading').onclose = () => { $('literal').textContent = '' }

$('undo').onclick = () => change(() => draft.undo())
$('clear').onclick = () => change(() => draft.edit(''))
$('back').onclick = backspace
$('english').onclick = () => language('en')
$('urdu').onclick = () => language('ur-PK')
$('keyboard').onclick = () => { keyboard = !keyboard; renderChoices() }
for (const tab of $('categories').children) tab.onclick = () => { category = tab.id; renderChoices() }
$('speak').onclick = () => {
  notify('')
  if (speech.saying) return speech.stop()
  speech.speak(draft)
}
$('voice-next').onclick = () => speech.next(draft.locale)
$('stop-now').onclick = () => speech.stop()
$('save').onclick = () => {
  speech.stop()
  const text = draft.text
  if (!text.trim()) return
  if (saved().includes(text)) return notify(words().duplicate)
  review.open(words().saveHint, text, words().save, () => {
    saved().push(text)
    if (category === 'saved') renderChoices()
    notify(words().stored)
  })
}
$('settings').onclick = () => { speech.stop(); $('preferences').showModal() }
for (const id of ['large', 'contrast']) {
  $(id).onclick = () => pressed($(id), document.documentElement.classList.toggle(id))
}
for (const seconds of [1, 1.6, 2.5, 4, 6]) {
  const step = button(String(seconds), () => {
    pace = seconds
    scan.setPace(seconds * 1000)
    for (const item of $('pace').children) pressed(item, item === step)
  })
  step.className = 'outlined'
  pressed(step, seconds === pace)
  $('pace').append(step)
}
$('erase').onclick = () => {
  review.open(words().eraseHint, words().eraseBody, words().erase, () => {
    erase()
    notify(words().erased)
    $('scan').focus()
  })
}
for (const dismiss of document.querySelectorAll('[data-dismiss]')) {
  dismiss.onclick = () => dismiss.closest('dialog').close()
}
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') speech.stop()
})
window.addEventListener('pagehide', erase)
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { speech.stop(); review.cancel() }
})
const observer = window.IntersectionObserver && new IntersectionObserver(([entry]) => {
  $('glance').hidden = entry.isIntersecting || entry.boundingClientRect.bottom > 0
})
bindDraft()
language('en')
$('workspace').hidden = false
$('fallback').hidden = true
