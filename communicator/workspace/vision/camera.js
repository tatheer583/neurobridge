import { Practice } from './blink.js'
import { createWriter } from './writer.js'

const text = {
  title: ['Eye typing', 'آنکھوں سے تحریر'],
  intro: ['Try blink scanning or look at four large choices. This experimental keyboard edits a private draft. It cannot speak or send it.', 'پلک جھپک کر یا چار بڑے خانوں کو دیکھ کر لکھیں۔ اس تجرباتی کی بورڈ پر پیغام صرف یہیں رہتا ہے۔ اسے سنایا یا بھیجا نہیں جا سکتا۔'],
  preview: ['Camera preview', 'کیمرے کا منظر'],
  heading: ['Practice guide', 'مشق کی ہدایات'],
  enable: ['Enable camera', 'کیمرہ چلائیں'],
  stop: ['Stop camera', 'کیمرہ بند کریں'],
  calibrate: ['Practice blinks', 'پلک جھپکنے کی مشق'],
  look: ['Calibrate gaze', 'نگاہ کی پیمائش'],
  type: ['Manual typing', 'دستی تحریر'],
  scan: ['Blink scanning', 'پلک سے اسکین'],
  aim: ['Gaze and blink', 'نگاہ اور پلک'],
  dwell: ['Hold gaze to type', 'نگاہ جما کر لکھیں'],
  pause: ['Pause', 'توقف'],
  resume: ['Resume', 'جاری رکھیں'],
  paused: ['Paused. You can still tap or type.', 'توقف ہے۔ آپ دستی طور پر لکھ سکتے ہیں۔'],
  repeat: ['Repeat last point', 'پچھلا نقطہ دہرائیں'],
  exit: ['Back', 'واپس'],
  back: ['Back a level', 'پچھلی سطح'],
  home: ['Main choices', 'مرکزی انتخاب'],
  letters: ['Letters', 'حروف'],
  draft: ['Draft', 'مسودہ'],
  undo: ['Undo', 'واپس کریں'],
  show: ['Show', 'دکھائیں'],
  speed: ['Seconds per choice', 'فی انتخاب سیکنڈ'],
  fixate: ['Keep still and look at the dot.', 'سر ساکن رکھ کر نقطہ دیکھیں۔'],
  validate: ['Check your gaze on each dot.', 'ہر نقطے کو دیکھیں۔'],
  checked: ['Gaze check', 'نگاہ کی جانچ'],
  passed: ['Check passed. Choose a mode below.', 'جانچ کامیاب رہی۔ نیچے طریقہ منتخب کریں۔'],
  median: ['Median error', 'درمیانی غلطی'],
  worst: ['Largest error', 'سب سے بڑی غلطی'],
  bias: ['Bias X/Y', 'انحراف X/Y'],
  drop: ['Dropped', 'خارج شدہ'],
  seconds: ['s', 'سیکنڈ'],
  release: ['Look at the center cross to begin each choice.', 'ہر انتخاب سے پہلے درمیان میں جمع کے نشان کو دیکھیں۔'],
  scanHint: ['Use a longer blink to choose the highlighted tile.', 'روشن خانہ منتخب کرنے کے لیے پلکیں ذرا دیر بند کریں۔'],
  aimHint: ['Look at a tile, then use a longer blink.', 'خانے کو دیکھیں اور پلکیں ذرا دیر بند کریں۔'],
  dwellHint: ['Keep looking at a tile until the bar fills.', 'پٹی بھرنے تک خانے پر نگاہ رکھیں۔'],
  manualHint: ['Type directly or choose a group to find a letter or phrase.', 'براہ راست لکھیں یا حرف یا جملے کے لیے گروپ منتخب کریں۔'],
  privacy: ['Video stays in this tab. No audio, recording or upload. Stop or leave the tab to clear your practice data. Press Escape to stop at any time.', 'ویڈیو اسی ٹیب میں رہتی ہے۔ آواز، ریکارڈنگ یا اپ لوڈ کا استعمال نہیں ہوتا۔ مشق کا ڈیٹا مٹانے کے لیے کیمرہ بند کریں یا ٹیب چھوڑ دیں۔ کسی بھی وقت Escape دبائیں۔'],
  manual: ['Open manual workspace', 'دستی مواصلاتی صفحہ کھولیں'],
  off: ['Camera off', 'کیمرہ بند ہے'],
  on: ['Camera on', 'کیمرہ چل رہا ہے'],
  pending: ['Starting camera', 'کیمرہ شروع ہو رہا ہے'],
  idle: ['Enable the camera when you’re ready. Sit comfortably with just your face in view.', 'جب آپ تیار ہوں تو کیمرہ چلائیں۔ آرام سے بیٹھیں اور صرف اپنا چہرہ سامنے رکھیں۔'],
  loading: ['Checking local files and waiting for camera permission…', 'مقامی فائلوں کی جانچ اور کیمرے کی اجازت کا انتظار ہے…'],
  missing: ['Local vision files could not load. Check the setup or use the manual workspace.', 'مقامی فائلیں نہیں کھل سکیں۔ سیٹ اپ چیک کریں یا دستی صفحہ استعمال کریں۔'],
  denied: ['Camera unavailable or permission declined. You can still use the manual workspace.', 'کیمرہ دستیاب نہیں یا اجازت نہیں ملی۔ آپ دستی صفحہ استعمال کر سکتے ہیں۔'],
  frame: ['Keep one face centered in good light. Move closer if needed.', 'اچھی روشنی میں ایک چہرہ درمیان میں رکھیں۔ ضرورت ہو تو قریب آئیں۔'],
  ready: ['Face in view. Practice blinks for scanning, or calibrate gaze for hands-free typing.', 'چہرہ نظر آ رہا ہے۔ اسکین کے لیے پلک جھپکنے کی مشق کریں یا نگاہ کی پیمائش کریں۔'],
  open: ['Look ahead with both eyes comfortably open for a moment.', 'دونوں آنکھیں آرام سے کھلی رکھ کر چند لمحے سامنے دیکھیں۔'],
  ordinary: ['Blink normally twice, a few seconds apart.', 'چند سیکنڈ کے وقفے سے دو بار معمول کے مطابق پلک جھپکیں۔'],
  deliberate: ['Close both eyes for about half a second, then reopen. Repeat after a few seconds.', 'دونوں آنکھیں تقریباً آدھے سیکنڈ کے لیے بند کر کے کھولیں۔ چند سیکنڈ بعد دہرائیں۔'],
  check: ['Check 1 of 2 · Blink normally once.', 'پہلی جانچ · ایک مرتبہ معمول کے مطابق پلک جھپکیں۔'],
  confirm: ['Check 2 of 2 · Try one longer blink.', 'دوسری جانچ · ایک مرتبہ ذرا دیر کے لیے آنکھیں بند کریں۔'],
  retry: ['Tracking changed or the blinks were too similar. Start again or use manual input.', 'چہرے کی پیمائش بدلی یا دونوں طرح کی حرکت میں فرق کم تھا۔ دوبارہ شروع کریں یا دستی صفحہ استعمال کریں۔'],
  practice: ['Check the counter with another long blink. Then choose blink scanning or calibrate gaze.', 'ایک بار مزید دیر تک پلکیں بند کر کے گنتی دیکھیں۔ پھر اسکین یا نگاہ کی پیمائش منتخب کریں۔'],
  detected: ['Long blinks detected', 'طویل جھپکوں کی تعداد']
}

const $ = id => document.getElementById(id)
const video = $('video')
let language = 0
let session = null
let message = 'idle'
const copy = key => text[key][language]
const writer = createWriter(copy, () => session, stop)

function render(key) {
  message = key
  const live = Boolean(session?.stream)
  const practice = session?.practice
  $('indicator').classList.toggle('live', live)
  $('indicator').textContent = copy(live ? 'on' : session ? 'pending' : 'off')
  $('start').hidden = !!session
  $('stop').hidden = !session
  $('calibrate').disabled = key !== 'ready' && key !== 'practice'
  $('look').disabled = key !== 'ready' && !(key === 'practice' && practice.count > 0)
  $('scan').hidden = key !== 'practice' || !practice.count
  $('instruction').textContent = copy(key)
  $('progress').textContent = key === 'practice' ? copy('detected') + ' · ' + practice.count :
    ['ordinary','deliberate'].includes(key) ? practice[key].length + ' / 2' : ''
  video.hidden = !live
  $('placeholder').hidden = live
}

function translate() {
  document.documentElement.dir = language ? 'rtl' : 'ltr'
  document.documentElement.lang = language ? 'ur-PK' : 'en'
  writer.language(document.documentElement.lang)
  $('language').lang = language ? 'en' : 'ur-PK'
  $('language').textContent = language ? 'English' : 'اردو'
  document.title = 'NeuroBridge · ' + copy('title')
  for (const node of document.querySelectorAll('[data-copy]')) node.textContent = copy(node.dataset.copy)
  render(message)
}

function release(stream) { stream?.getTracks().forEach(track => track.stop()) }
function stop(reason = 'idle') {
  writer.leave()
  const old = session
  session = null
  if (old) {
    clearTimeout(old.watchdog)
    old.worker?.terminate()
    if (old.callback != null) video.cancelVideoFrameCallback(old.callback)
    release(old.stream)
    old.practice = null
    video.srcObject = null
  }
  render(reason)
}

function watch(s, ms) {
  clearTimeout(s.watchdog)
  s.watchdog = setTimeout(() => { if (session === s) stop(s.stream ? 'retry' : 'missing') }, ms)
}

function schedule(s) {
  s.callback = video.requestVideoFrameCallback(async time => {
    if (session !== s) return
    try {
      const frame = await createImageBitmap(video)
      if (session !== s) return frame.close()
      try {
        s.worker.postMessage({frame,time}, [frame])
      } catch (error) {
        frame.close()
        throw error
      }
    } catch {
      if (session === s) stop('retry')
    }
  })
}

async function capture(s) {
  clearTimeout(s.watchdog)
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio:false, video:{width:{ideal:640}, height:{ideal:480}, facingMode:'user'}
    })
    if (session !== s) return release(stream)
    s.stream = stream
    for (const track of stream.getTracks()) {
      track.onended = track.onmute = () => { if (session === s) stop('denied') }
    }
    video.srcObject = stream
    render('frame')
    watch(s, 6000)
    await video.play()
    if (session === s) schedule(s)
  } catch {
    if (session === s) stop('denied')
  }
}

$('start').onclick = () => {
  if (session || document.hidden) return
  if (!navigator.mediaDevices?.getUserMedia || !video.requestVideoFrameCallback) return render('denied')
  const s = session = {}
  render('loading')
  $('stop').focus()
  try {
    s.worker = new Worker('/vision/landmarks.worker.js')
    watch(s, 30000)
    s.worker.onerror = () => { if (session === s) stop('missing') }
    s.worker.onmessage = ({data}) => {
      if (session !== s) return
      if (data.error) return stop('missing')
      if (data.ready) return capture(s)
      if (performance.now()-data.time > 500) return stop('retry')
      watch(s, 1500)
      let blink = false
      if (s.practice) {
        const p = s.practice
        const count = p.count
        const before = p.ordinary.length + p.deliberate.length + p.count
        p.update(data.time, data.eyes)
        blink = p.count !== count
        if (p.stage === 'retry') return stop('retry')
        if (message !== p.stage || before !== p.ordinary.length + p.deliberate.length + p.count) render(p.stage)
      } else {
        const next = data.eyes ? 'ready' : 'frame'
        if (message !== next) render(next)
      }
      writer.observe(data, blink)
      if (session === s) schedule(s)
    }
  } catch { stop('missing') }
}
$('calibrate').onclick = () => {
  if (session && ['ready','practice'].includes(message)) {
    session.practice = new Practice()
    render('open')
    $('stop').focus()
  }
}
$('stop').onclick = () => { stop(); $('start').focus() }
$('language').onclick = () => { language = 1-language; translate() }
document.addEventListener('keydown', e => { if (e.key === 'Escape') stop() })
document.addEventListener('visibilitychange', () => { if (document.hidden) stop() })
window.addEventListener('pagehide', () => stop())
window.addEventListener('resize', () => { if (session?.practice || (session && !$('station').hidden)) stop('retry') })
navigator.mediaDevices?.addEventListener('devicechange', () => { if (session?.stream) stop('denied') })
translate()
