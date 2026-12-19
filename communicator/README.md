# Communication tools

The optional [eye keyboard](../docs/phase-4.md) opens in a separate tab at [Eye typing](http://127.0.0.1:8010/vision). It uses a separate draft. Camera permission applies only to that page. The manual workspace below continues to work without vision assets.

## Communication workspace

From the repository root, run `uv run --no-sync neurobridge assist` in the installed research environment. Open [Communicate](http://127.0.0.1:8010/communicate). The workspace starts on loopback only. Use Ctrl+C in that terminal to stop it.

For a smaller installation, use the [two-package setup](../README.md#try-it) or install FastAPI and Uvicorn into a dedicated Python 3.11 environment. From the checkout, the following command uses the active environment and needs no internet once those dependencies are installed.

```sh
python -m uvicorn communicator.assist.app:app --host 127.0.0.1 --port 8010 --no-proxy-headers --no-access-log
```

- Choose English or اردو. Switching languages keeps the draft. Each language has its own keyboard, common phrases and personal list.
- Type, tap a phrase or use the on-screen keyboard. A selection replaces highlighted text. **Clear** can be reversed with **Undo**. **Show message** opens a large reading view. Scroll controls appear for long messages.
- **Save phrase** previews the exact text. Cancel leaves the list unchanged. Find your phrases under **Saved**. Use the trash button beside an entry to review its removal.
- **Speak** requires a voice the browser reports as local. English supports regional English voices. Urdu requires a Pakistani Urdu voice tagged `ur-PK`. No voice pack is bundled. Use **Settings** to inspect available voices. Editing the draft, switching language, pressing Escape or using **Stop speech** cancels playback.
- **Start scan** outlines groups in turn. Press Space to enter a group, then Space again to choose an item. A switch that sends Space works the same way. The group cycle includes language, settings, editing and stopping. Open dialogs scan their own controls. A held key does not select repeatedly. Escape, Tab, loss of focus or direct interaction stops the scan. Set the pace from 1 to 6 seconds per step under **Settings**.
- **Settings → Erase session** asks for confirmation. It removes the draft, undo history and personal phrases in both languages. Cancel is initially focused. Closing or reloading the page starts a new session.

The workspace keeps text in browser memory. It has no send operation or external model, requests no camera or microphone permissions, and does not write browser storage. The page continues working after the server stops until you reload it. The device's keyboard, browser extensions, operating system and speech implementation have their own privacy behavior. Use invented text for testing. The [portable board](frontend/board.html) remains independent and opens without a server. Your draft does not transfer.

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

With the full Python environment, Chrome and Node 22 installed and ports 18847 and 18848 free, run `npm ci --ignore-scripts` and `npm test` from the repository root. Node, Playwright Core and axe-core are development tools only. The tests cover the dashboard, direct-file board, offline workspace, mobile layout, grouped scanning, review, cancellation and session erase. The speech tests use controlled voice lists and play no audio. Physical switches, screen readers, native language review and pronunciation need separate evaluation.
