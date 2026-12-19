// All positions use the four-choice panel's own coordinate system, independent of text direction.
export const targets = [
  [.5,.5], [.2,.2], [.8,.2], [.8,.8], [.2,.8],
  [.75,.25], [.25,.75], [.5,.5], [.25,.25], [.75,.75]
]
const median = data => [...data].sort((a,b) => a-b)[Math.floor(data.length/2)]
const mean = data => data.reduce((a,b) => a+b,0) / data.length
const center = rows => rows[0].map((_,i) => median(rows.map(row => row[i])))
const distance = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1])
const valid = (row,n) => row?.length === n && row.every(Number.isFinite)

export function compatible(base, pose) {
  // Nose displacement in face widths, relative apparent size, roll and yaw proxy.
  return valid(pose,5) && pose[2] > 0 && Math.hypot(base[0]-pose[0],base[1]-pose[1]) < .12*base[2] &&
    Math.abs(pose[2]/base[2]-1) < .13 && Math.abs(pose[3]-base[3]) < .12 && Math.abs(pose[4]-base[4]) < .08
}

// Center the inputs and solve a two-output ridge regression. Only the first five fixations fit it.
export function fit(rows) {
  if (rows.length !== targets.length || rows.some(row => !valid(row,2))) return null
  const train = rows.slice(0,5)
  const origin = [0,1].map(i => mean(train.map(row => row[i])))
  const shifted = train.map(([x,y]) => [x-origin[0], y-origin[1]])
  const sum = fn => shifted.reduce((s,[x,y],i) => s + fn(x,y,i),0)
  const xx = sum(x => x*x), xy = sum((x,y) => x*y), yy = sum((x,y) => y*y)
  if (Math.min(xx,yy) < .0004 || xx*yy-xy*xy < .12*xx*yy) return null
  const ridge = .00001
  const a = xx+ridge, b = yy+ridge, det = a*b-xy*xy
  const coefficients = [0,1].map(k => {
    const u = sum((x,y,i) => x*(targets[i][k]-.5))
    const v = sum((x,y,i) => y*(targets[i][k]-.5))
    return [(b*u-xy*v)/det,(a*v-xy*u)/det]
  })
  const predict = ([x,y]) => coefficients.map(([u,v]) => .5 + u*(x-origin[0]) + v*(y-origin[1]))
  const residuals = rows.slice(5).map((row,i) => predict(row).map((n,j) => n-targets[i+5][j]))
  const errors = residuals.map(([x,y]) => Math.hypot(x,y))
  const worst = Math.max(...errors)
  if (!Number.isFinite(worst) || worst > .16 || median(errors) > .1) return null
  return {
    predict, margin: Math.max(.07, worst+.025),
    metrics: {median:median(errors), worst, bias:[0,1].map(k => mean(residuals.map(row => row[k])))}
  }
}

export class Calibration {
  rows = []
  window = []
  since = null
  last = null
  base = null
  dropped = 0
  total = 0
  resetWindow() {
    this.since = null
    this.window = []
    this.last = null
  }
  repeat() {
    this.resetWindow()
    this.rows.pop()
    if (!this.rows.length) this.base = null
  }
  observe({time, gaze, eyes, pose}) {
    this.total++
    if (!Number.isFinite(time) || !valid(pose,5) || pose[2] <= 0 || !valid(eyes,2)) return 'lost'
    if (this.base && !compatible(this.base,pose)) return 'lost'
    if (!valid(gaze,2) || Math.min(...eyes) < .12 || (this.last !== null && (time-this.last > 180 || time <= this.last))) {
      this.dropped++
      this.resetWindow()
      return 'waiting'
    }
    this.last = time
    this.since ??= time
    if (time-this.since < 650) return 'waiting'
    this.window.push({time,gaze,pose})
    if (this.window.length < 8 || time-this.window[0].time < 600) return 'waiting'
    const point = center(this.window.map(s => s.gaze))
    const stable = this.window.filter(s => distance(s.gaze,point) < .024)
    if (stable.length < this.window.length*.8) {
      this.dropped += this.window.length
      this.resetWindow()
      return 'waiting'
    }
    this.base ??= center(stable.map(s => s.pose))
    this.rows.push(point)
    this.resetWindow()
    if (this.rows.length < targets.length) return 'next'
    this.model = fit(this.rows)
    return this.model ? 'passed' : 'failed'
  }
}
