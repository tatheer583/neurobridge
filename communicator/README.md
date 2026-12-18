# Communication tools

## Use the board without a server

Open [board.html](frontend/board.html) directly in a modern browser. A copy of that single file works offline. Choose English or Urdu. You can type, select phrases or open the on-screen keyboard. Switching languages keeps the existing draft. Personal phrases last only for the current session.

- **Show message** opens a large reading view. Back or Escape closes it.
- **Speak** requests a voice the browser reports as local for the selected language. If none is available, use the reading view. Voice availability and privacy depend on the device. Stop speech cancels playback.
- **Start scan** cycles through the keyboard toggle, visible choices, message actions and stop control. Select the outlined option with Space or a switch mapped to Space. Change the interval before starting. Escape, Tab, loss of focus or direct interaction stops scanning. A partner may need to set up the switch. This is a single-level scan, so reaching later letters can be slow.
- **Clear** is reversible with Undo. **Erase session** clears the draft, local undo stack and both custom phrase lists. The page uses no persistent web storage. Device software, input methods, screenshots and print queues may retain information.
- **Print board** prints the displayed vocabulary, including custom phrases, without the draft. Check the preview before printing.

This prototype has no emergency service or EEG connection. Keep a trusted means of communication available.

## Research dashboard

From the repository root, run `uv run neurobridge serve`. Open [the local dashboard](http://127.0.0.1:8000/) or [the manual board](http://127.0.0.1:8000/board). Both research services accept loopback connections only. The simulator checks the browser origin and requires a local cookie issued when opening the dashboard. Reload the page after a server restart. These controls provide no per-person authentication. Use invented text when simulating.

Selecting a matrix target starts a synthetic trial. The server receives the target, settings and up to three preceding symbols from the dashboard. The matrix has A–Z, digits 1–9 and underscore for space. The separate manual board supports zero and Unicode. Review the proposed output before adding or discarding it. A low score at the repetition limit is flagged. Stop simulation aborts the pending sequence. No predicted text is spoken automatically.

| Interface | Role |
| --- | --- |
| `POST /api/simulate-trial` | Single synthetic trial with optional integer seed |
| `/ws/speller` | WebSocket sequence frames from the same simulation logic |
| `GET /api/replay` | Aggregate EXP-03 position results |
| `GET /api/personalization` | Aggregate EXP-04 setup comparison |
| `GET /api/benchmarks` | EXP-01 and EXP-02 summaries from the reference bundle or the [selected local run](../docs/phase-2.md) |

For the older score-based API, run `uv run uvicorn communicator.backend.app:app --port 8001`. This separate app serves the classic demo and exposes `/api/matrix`, `/api/decode` and `/api/simulate`. Its codes 1–6 are columns. The native BNCI replay reads 1–6 as rows and checks the file's class labels.

Tied row or column maxima return `decision="abstain"` with a null `selected_symbol`. The classic `char` and `predicted` fields retain the forced choice for older experiments. Use the decision and selected symbol for new integrations. Every simulation remains separate from communication actions.

## Browser integration test

With the Python virtual environment set up, Chrome installed and port 18847 free, run `npm install --no-save --package-lock=false playwright-core` and `node tests/browser.cjs` from the repository root. The script runs a temporary loopback server and headless Chrome. It checks the two layouts, editing, switch selection, dashboard results, review and cancellation. Physical switches, screen readers and voice playback require separate evaluation.
