// Web Speech may expose network voices. Never let the browser pick a default.
export class LocalSpeech {
  constructor(onChange, onError) {
    this.engine = window.speechSynthesis
    this.onChange = onChange
    this.onError = onError
    this.saying = null
    this.voiceIds = new Map()
    this.engine?.addEventListener('voiceschanged', () => {
      if (this.saying && !this.options(this.saying.lang).includes(this.saying.voice)) this.stop()
      this.onChange()
    })
  }

  options(locale) {
    if (!this.engine || !window.SpeechSynthesisUtterance) return []
    try {
      const wanted = locale.toLowerCase().replaceAll('_', '-')
      return this.engine.getVoices().filter(voice => {
        const lang = voice.lang.toLowerCase().replaceAll('_', '-')
        const match = wanted === 'en' ? lang.split('-')[0] === 'en' : lang === wanted
        return voice.localService === true && match
      })
    } catch {
      return []
    }
  }

  voice(locale) {
    const choices = this.options(locale)
    return choices.find(v => v.voiceURI === this.voiceIds.get(locale)) || choices[0]
  }

  next(locale) {
    this.stop()
    const choices = this.options(locale)
    if (!choices.length) return
    const index = choices.indexOf(this.voice(locale))
    this.voiceIds.set(locale, choices[(index + 1) % choices.length].voiceURI)
    this.onChange()
  }

  stop() {
    if (!this.saying) return
    this.saying = null
    this.engine.cancel()
    this.onChange()
  }

  speak(draft) {
    this.stop()
    const voice = this.voice(draft.locale)
    if (!voice || !draft.text.trim()) return this.onChange()
    const revision = draft.revision
    const utterance = new SpeechSynthesisUtterance(draft.text)
    utterance.voice = voice
    utterance.lang = voice.lang
    this.saying = utterance
    const finish = failed => {
      if (this.saying !== utterance || draft.revision !== revision) return
      this.saying = null
      this.onChange()
      if (failed) this.onError()
    }
    utterance.onend = () => finish(false)
    utterance.onerror = () => finish(true)
    this.onChange()
    try { this.engine.speak(utterance) }
    catch { finish(true) }
  }
}
