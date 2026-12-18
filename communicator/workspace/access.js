// A single switch sends Space. Choose a group, then a control within the group.
// The scanner never invokes a control from a timer or a focus event.
export function setupScan($, words, describe) {
  let active = false
  let group = null
  let current = null
  let timer = null
  let interval = 1600
  let held = false
  const modal = () => [...document.querySelectorAll('dialog[open]')].at(-1)
  const visible = node => node && node.isConnected && !node.disabled && node.getClientRects().length

  function options() {
    const dialog = modal()
    if (dialog) return [...dialog.querySelectorAll('button')].filter(visible)
    if (group) return [...group.querySelectorAll('button'), $('scan-back'), $('stop-scan')].filter(visible)
    const tiles = document.querySelectorAll('#tiles [data-group]')
    const tools = document.querySelectorAll('#workspace [data-group]:not([data-group="row"])')
    const stopSpeech = $('speak').dataset.speaking === 'true' ? [$('speak')] : []
    return [...stopSpeech, ...tiles, ...tools, $('stop-scan')].filter(node =>
      visible(node) && (node.matches('button') || [...node.querySelectorAll('button')].some(visible)))
  }

  function mark(node) {
    current?.classList.remove('scan-target')
    current = node
    if (!node) return
    node.classList.add('scan-target')
    node.scrollIntoView({block:'center', inline:'nearest', behavior:'instant'})
    const containing = modal() || $('workspace')
    const announcement = containing.querySelector('[data-announce]')
    announcement.textContent = describe(node)
    $('scan-hint').textContent = words()[group || modal() ? 'chooseItem' : 'chooseGroup']
    $('scan-back').hidden = !group
  }

  function schedule() {
    clearTimeout(timer)
    if (active && !held) timer = setTimeout(advance, interval)
  }

  function advance() {
    if (!active) return
    const choices = options()
    mark(choices[(choices.indexOf(current) + 1) % choices.length])
    schedule()
  }

  function reset() {
    if (!active) return
    group = null
    mark(null)
    advance()
  }

  function setActive(value) {
    active = value
    clearTimeout(timer)
    mark(null)
    group = null
    $('scanbar').hidden = !value
    $('scan').setAttribute('aria-pressed', String(value))
    $('scan').lastChild.textContent = words()[value ? 'stopScan' : 'scan']
    for (const item of document.querySelectorAll('[data-announce]')) item.textContent = ''
    if (value) {
      $('scan').focus({preventScroll:true})
      advance()
    }
  }

  function stop() {
    if (active) {
      setActive(false)
      $('scan-announcement').textContent = words().scanStopped
    }
  }

  function choose() {
    if (!visible(current) || !options().includes(current)) return reset()
    if (!current.matches('button')) {
      group = current
      $('scan-back').hidden = false
      mark(null)
      advance()
      return
    }
    const chosen = current
    if (chosen === $('stop-scan') || chosen === $('scan')) return stop()
    if (chosen !== $('scan-back')) chosen.click()
    reset()
  }

  $('scan').onclick = () => setActive(!active)
  $('stop-scan').onclick = stop
  $('scan-back').onclick = reset
  $('scan-announcement').dataset.announce = ''
  for (const dialog of document.querySelectorAll('dialog')) {
    const announcement = document.createElement('div')
    announcement.className = 'sr'
    announcement.dataset.announce = ''
    announcement.setAttribute('role','status')
    dialog.append(announcement)
  }
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' || event.key === 'Tab') return stop()
    if (!active) {
      if (event.repeat && event.target.closest('button')) event.preventDefault()
      return
    }
    if (event.key === 'Enter') return event.preventDefault()
    if (event.code !== 'Space' && event.key !== ' ') return
    event.preventDefault()
    if (held || event.repeat) return
    held = true
    clearTimeout(timer)
    choose()
  })
  document.addEventListener('keyup', event => {
    if (!held || (event.code !== 'Space' && event.key !== ' ')) return
    held = false
    event.preventDefault()
    schedule()
  })
  document.addEventListener('pointerdown', event => {
    if (!event.target.closest('#scan, #stop-scan, #scan-back')) stop()
  })
  window.addEventListener('blur', () => { held = false; stop() })
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { held = false; stop() }
  })
  return {stop, reset, setPace(ms) { interval = ms; schedule() }}
}
