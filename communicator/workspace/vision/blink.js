// Calibration and duration classification. UI target selection is handled separately.
const median = values => [...values].sort((a,b) => a-b)[Math.floor(values.length/2)]

export class Practice {
  stage = 'open'
  samples = []
  ordinary = []
  deliberate = []
  count = 0
  last = null
  openSince = null
  closedAt = null
  reopenedAt = null
  readyAt = 0

  update(t, eyes) {
    if (this.stage === 'retry') return
    if (!Number.isFinite(t) || (this.last !== null && (t <= this.last || t-this.last > 180)) ||
        eyes?.length !== 2 || !eyes.every(x => Number.isFinite(x) && x >= 0 && x < 1)) {
      this.stage = 'retry'
      return
    }
    this.last = t
    if (this.stage === 'open') {
      if (Math.min(...eyes) < .12) { this.samples = []; return }
      this.samples.push({t,eyes})
      if (t-this.samples[0].t < 1200 || this.samples.length < 12) return
      this.base = [0,1].map(i => median(this.samples.map(s => s.eyes[i])))
      const steady = this.samples.every(s => s.eyes.every((x,i) => Math.abs(x/this.base[i]-1) < .28))
      this.samples = []
      if (steady) this.stage = 'ordinary'
      return
    }

    const ratios = eyes.map((x,i) => x / this.base[i])
    const open = ratios.every(x => x >= .75 && x < 1.6)
    const closed = ratios.every(x => x < .45)
    if (this.closedAt === null) {
      if (t < this.readyAt) return
      if (open) {
        this.openSince ??= t
        this.lastOpen = t
      } else if (closed && this.openSince !== null && this.lastOpen-this.openSince >= 250 &&
                 t-this.lastOpen <= 180) {
        this.closedAt = t
        this.openSince = null
      } else if (t-this.lastOpen > 180) this.openSince = null
      return
    }
    // A second closure during reopening could otherwise extend a short blink.
    if (!open && this.reopenedAt !== null) { this.stage = 'retry'; return }
    if (open) this.reopenedAt ??= t
    const duration = (this.reopenedAt ?? t) - this.closedAt
    if (duration > 1500) { this.stage = 'retry'; return }
    if (this.reopenedAt === null || t-this.reopenedAt < 180) return
    this.closedAt = this.reopenedAt = null
    this.readyAt = t + 600

    if (this.stage === 'ordinary') {
      this.ordinary.push(duration)
      if (this.ordinary.length === 2) this.stage = 'deliberate'
    } else if (this.stage === 'deliberate') {
      this.deliberate.push(duration)
      if (this.deliberate.length < 2) return
      const short = Math.max(...this.ordinary), long = Math.min(...this.deliberate)
      if (long < 400 || long-short < 200) { this.stage = 'retry'; return }
      this.threshold = (short+long)/2
      this.stage = 'check'
    } else if (this.stage === 'check') {
      this.stage = duration < this.threshold ? 'confirm' : 'retry'
    } else if (this.stage === 'confirm') {
      this.stage = duration >= this.threshold ? 'practice' : 'retry'
    } else if (duration >= this.threshold) {
      this.count++
    }
  }
}
