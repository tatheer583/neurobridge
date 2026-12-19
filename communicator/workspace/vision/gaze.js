// No control is invoked here. Callers map a single returned zone to an editable draft action.
export function zoneAt(point, margin) {
  if (!point || point.some(x => !Number.isFinite(x) || x < 0 || x > 1 || Math.abs(x-.5) < margin)) return null
  return Number(point[0] > .5) + 2*Number(point[1] > .5)
}

export class Focus {
  zone = null
  since = 0
  released = false
  neutral = null
  frozen = null
  last = null
  progress = 0
  constructor(mode, pace) {
    this.mode = mode
    this.pace = pace
    this.released = mode === 'scan'
    if (this.released) this.zone = 0
  }
  update(t, point, margin, open, closing, blink) {
    if (!Number.isFinite(t) || (this.last !== null && (t <= this.last || t-this.last > 180))) {
      this.invalid = true
    }
    if (this.invalid) return null
    this.since = this.last === null ? t : this.since
    this.last = t
    const scan = this.mode === 'scan'
    const zone = scan ? this.zone : zoneAt(point,margin)
    if (!this.released) {
      if (open && point?.every(x => Math.abs(x-.5) < .13)) {
        this.neutral ??= t
        if (t-this.neutral >= 300) this.released = true
      } else this.neutral = null
      return null
    }
    if (this.mode !== 'dwell' && (closing || blink)) {
      // Keep the pre-closure target. A different target during reopening cancels the gesture.
      if (!this.frozen) this.frozen = {zone:this.zone, armed:this.zone !== null && t-this.since >= 300}
      if (open && zone !== this.frozen.zone) this.frozen.armed = false
      if (!blink) return null
      const choice = this.frozen.armed && open ? this.frozen.zone : null
      this.frozen = null
      this.since = t
      return choice
    }
    if (this.frozen) {
      this.frozen = null
      this.since = t
    }
    if (!open || zone === null) {
      if (!scan) this.zone = null
      this.progress = 0
      this.since = t
      return null
    }
    if (zone !== this.zone) {
      this.zone = zone
      this.since = t
    }
    this.progress = Math.min(1,(t-this.since)/this.pace)
    if (this.progress >= 1) {
      if (scan) {
        this.zone = (this.zone+1)%4
        this.since = t
        this.progress = 0
      } else if (this.mode === 'dwell') {
        this.released = false
        this.neutral = null
        this.zone = null
        return zone
      }
    }
    return null
  }
}
