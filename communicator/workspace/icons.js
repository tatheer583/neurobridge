// All artwork is local. Labels live on the controls, never in the SVGs.
const paths = {
  shield: 'M12 2 3.8 5.5v6Q4 18 12 22q8-4 8.2-10.5v-6Z M8.5 11.5l2.5 2.6 5-5.2',
  settings: 'M3 6h4m4 0h10M3 18h10m4 0h4M3 12h12m4 0h2M11 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M19 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  undo: 'M9 4 3 10l6 6M3 10h11a7 7 0 0 1 7 7v2',
  back: 'M8 5h12q2 0 2 2v10q0 2-2 2H8l-6-7Z M12 9l6 6m0-6-6 6',
  trash: 'M3 6h18M9 6V3h6v3M5.5 6l1 15h11l1-15M10 10v7m4-7v7',
  show: 'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M7 10h10M7 14h7',
  speak: 'M3 9h4l5-4v14l-5-4H3Z M15.7 8.5a5 5 0 0 1 0 7M19 5.5a9 9 0 0 1 0 13',
  stop: 'M5 5h14v14H5Z',
  star: 'M12 2.5 15 9l7 .8-5 4.9L18.3 22 12 18.5 5.7 22 7 14.7 2 9.8 9 9Z',
  scan: 'M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5M3 12h18',
  keyboard: 'M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2ZM6 9h.1M10 9h.1M14 9h.1M18 9h.1M6 12h.1M10 12h.1M14 12h.1M18 12h.1M8 15.5h8',
  external: 'M14 3h7v7m0-7L10 14M9 5H4v15h15v-5',
  large: 'M2 19 8 5l6 14M4 14h8M15 11h5v8m0-4q-6-1-5 2.5t5 0',
  contrast: 'M12 3a9 9 0 1 1 0 18 9 9 0 1 1 0-18v18M15 4v16M18 6v12',
  yes: 'm4 12 5 5L20 6',
  no: 'M5.5 5.5l13 13M5.5 18.5l13-13',
  wait: 'M6 13V6a1.7 1.7 0 0 1 3.4 0v5-7a1.7 1.7 0 0 1 3.4 0v7-6a1.7 1.7 0 0 1 3.4 0v7-4a1.7 1.7 0 0 1 3.4 0v7a7 7 0 0 1-12.5 4l-4.5-6q-.6-2.5 1.9-2Z',
  help: 'M12 2.5a9.5 9.5 0 1 1 0 19 9.5 9.5 0 1 1 0-19M12 8a4 4 0 1 1 0 8 4 4 0 1 1 0-8M5 5l4 4m6 6 4 4M5 19l4-4m6-6 4-4',
  water: 'M12 2C10 6 5 10 5 14a7 7 0 0 0 14 0C19 10 14 6 12 2ZM8.7 14q.3 2.7 2.7 3.2',
  pause: 'M6 5h4v14H6ZM14 5h4v14h-4Z',
  repeat: 'M4 10a8.2 8.2 0 1 1 1 7M4 4v6h6',
  talk: 'M21 11a9 8 0 0 1-9 8 10 9 0 0 1-4-1l-5 2 1-5a9 8 0 1 1 17-4ZM8 11h.1m3.9 0h.1m3.9 0h.1',
  thanks: 'M12 21 3.8 13c-6-7 3-14 8.2-7 5.2-7 14.2 0 8.2 7Z',
  pain: 'M2 12h5l3-8 4 16 3-8h5',
  move: 'M3 12h18M7 8l-4 4 4 4m10-8 4 4-4 4M12 3v18M9 6l3-3 3 3m-6 12 3 3 3-3',
  bath: 'M3 9h10v4q0 5 6 5h1v3H9v-4Q3 16 3 9ZM13 13V3h7v10h-7',
  hot: 'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1M12 7a5 5 0 1 1 0 10 5 5 0 1 1 0-10',
  cold: 'M12 2v20M3 7l18 10M3 17 21 7M9 4l3 3 3-3M9 20l3-3 3 3',
  food: 'M4 3v6q4 6 8 0V3M8 3v18M19 21V3q-5 1-4 11h4',
  quiet: 'M3 9h4l5-4v14l-5-4H3ZM16 9l6 6m-6 0 6-6',
  fine: 'M12 2.5a9.5 9.5 0 1 1 0 19 9.5 9.5 0 1 1 0-19M9 10h.1m5.9 0h.1M8 14q4 5 8 0',
  clock: 'M12 2.5a9.5 9.5 0 1 1 0 19 9.5 9.5 0 1 1 0-19M12 6v6l4 2',
}
const aliases = {hello:'wait', slow:'speak', light:'hot', heart:'thanks'}

export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg'
  const svg = document.createElementNS(ns, 'svg')
  svg.setAttribute('viewBox', '0 0 24 24')
  svg.setAttribute('aria-hidden', 'true')
  svg.classList.add('icon')
  const path = document.createElementNS(ns, 'path')
  path.setAttribute('d', paths[aliases[name] || name])
  svg.append(path)
  return svg
}

export function label(node, text, symbol = node.dataset.icon) {
  if (!symbol) {
    node.textContent = text
    return
  }
  const caption = document.createElement('span')
  caption.textContent = text
  node.replaceChildren(icon(symbol), caption)
}
