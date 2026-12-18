// One in-memory draft. Selection offsets use the textarea's UTF-16 offsets.
export class Draft {
  text = ''
  revision = 0
  history = []
  saved = {en: [], 'ur-PK': []}
  locale = 'en'

  edit(next) {
    if (this.text === next) return
    this.history.push(this.text)
    if (this.history.length > 40) this.history.shift()
    this.text = next
    this.revision++
  }

  undo() {
    if (!this.history.length) return
    this.text = this.history.pop()
    this.revision++
  }

  insert(content, start, end, phrase = false) {
    const left = this.text.slice(0, start)
    const right = this.text.slice(end)
    const before = phrase && /\S$/u.test(left) ? ' ' : ''
    const after = phrase && /^\S/u.test(right) ? ' ' : ''
    const prefix = left + before + content
    this.edit(prefix + after + right)
    return prefix.length
  }

  backspace(start, end) {
    if (start === end && start) {
      const left = this.text.slice(0, start)
      const previous = typeof Intl.Segmenter === 'function'
        ? new Intl.Segmenter(this.locale).segment(left).containing(start - 1).segment
        : Array.from(left).at(-1)
      start -= previous.length
    }
    return this.insert('', start, end)
  }

  switchLanguage(locale) {
    this.locale = locale
    this.revision++
  }

  erase() {
    this.history.length = 0
    this.saved.en.length = 0
    this.saved['ur-PK'].length = 0
    this.text = ''
    this.revision++
  }
}
