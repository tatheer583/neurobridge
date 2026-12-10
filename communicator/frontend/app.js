const state = {
  rows: [],
  cells: new Map(),
  target: "R",
  running: false,
};

const gridEl = document.getElementById("grid");
const statusEl = document.getElementById("status");
const targetInput = document.getElementById("target");
const targetOut = document.getElementById("targetOut");
const predEl = document.getElementById("pred");
const verdictEl = document.getElementById("verdict");
const logEl = document.getElementById("log");
const runBtn = document.getElementById("run");
const repsInput = document.getElementById("reps");
const repsVal = document.getElementById("repsVal");
const noiseInput = document.getElementById("noise");
const noiseVal = document.getElementById("noiseVal");

function charPosition(ch) {
  for (let r = 0; r < state.rows.length; r++) {
    const c = state.rows[r].indexOf(ch);
    if (c >= 0) return { row: r, col: c };
  }
  return null;
}

function setTarget(ch) {
  ch = (ch || "").toUpperCase().slice(0, 1);
  if (!ch || !charPosition(ch)) return;
  state.target = ch;
  targetInput.value = ch;
  targetOut.textContent = ch;
  for (const [char, el] of state.cells) {
    el.classList.toggle("target", char === ch);
  }
}

function buildGrid() {
  gridEl.innerHTML = "";
  state.cells.clear();
  state.rows.forEach((row) => {
    for (const ch of row) {
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.textContent = ch;
      cell.dataset.char = ch;
      cell.addEventListener("click", () => setTarget(ch));
      gridEl.appendChild(cell);
      state.cells.set(ch, cell);
    }
  });
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function clearFlash() {
  for (const el of state.cells.values()) el.classList.remove("flash");
}

function highlight(code) {
  clearFlash();
  if (code >= 1 && code <= 6) {
    const col = code - 1;
    for (const [ch, el] of state.cells) {
      if (charPosition(ch).col === col) el.classList.add("flash");
    }
  } else if (code >= 7 && code <= 12) {
    const row = code - 7;
    for (const [ch, el] of state.cells) {
      if (charPosition(ch).row === row) el.classList.add("flash");
    }
  }
}

async function animate(sequence, reps) {
  const flashMs = 55;
  const gapMs = 15;
  for (let i = 0; i < sequence.length; i++) {
    highlight(sequence[i]);
    await sleep(flashMs);
    clearFlash();
    await sleep(gapMs);
    if (!state.running) return;
  }
}

async function run() {
  if (state.running) return;
  state.running = true;
  runBtn.disabled = true;
  predEl.textContent = "…";
  verdictEl.textContent = "";
  verdictEl.className = "verdict";
  logEl.textContent = "";

  const target = state.target;
  const nReps = Number(repsInput.value);
  const noise = Number(noiseInput.value);

  logEl.textContent += `Target ${target} · ${nReps} reps · noise ${noise}\n`;

  try {
    const resp = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target, n_reps: nReps, noise }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    await animate(data.sequence, data.n_reps);
    clearFlash();

    predEl.textContent = data.predicted;
    if (data.correct) {
      verdictEl.textContent = "✓ correct";
      verdictEl.className = "verdict good";
    } else {
      verdictEl.textContent = "✗ mis-decoded";
      verdictEl.className = "verdict bad";
    }
    logEl.textContent +=
      `col code ${data.col_code}, row code ${data.row_code}\n` +
      `predicted ${data.predicted}\n`;
    logEl.scrollTop = logEl.scrollHeight;
  } catch (err) {
    logEl.textContent += `error: ${err.message}\n`;
  } finally {
    state.running = false;
    runBtn.disabled = false;
  }
}

async function init() {
  try {
    const resp = await fetch("/api/matrix");
    const data = await resp.json();
    state.rows = data.rows;
    buildGrid();
    setTarget(state.target);
    statusEl.textContent = "ready · demo mode";
  } catch (err) {
    statusEl.textContent = "backend unavailable";
    logEl.textContent = String(err);
  }
}

repsInput.addEventListener("input", () => {
  repsVal.textContent = repsInput.value;
});
noiseInput.addEventListener("input", () => {
  noiseVal.textContent = noiseInput.value;
});
targetInput.addEventListener("input", () => {
  const ch = targetInput.value.toUpperCase().slice(0, 1);
  if (charPosition(ch)) setTarget(ch);
});
runBtn.addEventListener("click", run);

init();
