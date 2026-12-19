# Phase 4 · Local eye typing

The experimental eye keyboard lets you build and show a local English or Urdu draft. It has no speech, message delivery or EEG connection. A blink can be misclassified. Keep your usual communication method available. The [manual workspace](../communicator/README.md) stays independent.

## Try the local preview

In a source checkout, complete the [one-time asset setup](#recreate-the-optional-assets) for camera input. Start the server from the project root.

```sh
uv run --no-sync neurobridge assist
```

Open [Eye typing](http://127.0.0.1:8010/vision) in Chrome or use the link at the bottom of [Communicate](http://127.0.0.1:8010/communicate). Choose **Manual typing** to try the keyboard without a camera. For camera input, select **Enable camera** and check the mirrored preview. Choose one of these methods.

| Method | How to start | How to choose |
| --- | --- | --- |
| Blink scanning | Choose **Practice blinks**. Follow the prompts for open eyes, ordinary and longer blinks. After the two checks, test another long blink on the practice counter. Choose **Blink scanning**. | Watch the highlight move. Use a longer blink while the desired tile is highlighted. No gaze calibration is needed. |
| Gaze dwell | Choose **Calibrate gaze**. Look at each of ten dots, keeping your head still. After a successful check, choose **Hold gaze to type**. | Look at the center cross, then hold your gaze on one tile until its bar fills. Return to the cross before each new selection. |
| Gaze and blink | Complete blink practice and the counter check first, then gaze calibration. Choose **Gaze and blink**. | Look at the cross and then steadily at a tile. Use a longer blink and reopen on the same tile. |

Choose groups until you reach a letter, digit or phrase. **Edit message** includes space, delete and undo. You can also tap a tile, edit the draft directly or choose **Show** for large print. Direct interaction pauses automatic selection. The pace control sets scan and dwell times. A partner may help with setup, pause or resume.

**Stop camera**, Escape and leaving the tab end capture and clear calibration. **Pause** suspends selection while the camera stays on. **Back** returns to setup. If tracking fails, use **Manual typing** to recover the draft. Reloading or closing the tab clears it. A pending browser prompt may remain visible after stopping. Any late stream is immediately stopped.

## Recreate the optional assets

From a fresh source checkout, install the [research environment](../README.md#try-it) and Node 22 or newer. Run these two commands once with network access.

```sh
npm ci --ignore-scripts
uv run --no-sync python -m communicator.assist.vision
```

The npm lock pins MediaPipe Tasks Vision 0.10.21. The Python command downloads the [Face Landmarker float16 v1 model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) into the ignored build folder if absent. It verifies SHA-256 for the model, module, and both WebAssembly variants. Existing mismatched files fail verification. The wheel contains the manual app and practice code. The optional runtime and model require the source setup. See [Google's Face Landmarker reference](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).

## What the page measures

A browser worker processes one video frame at a time and discards it. It checks for one detected face with both eyes in frame. It measures the lid gap and iris offset relative to the eye corners using the [MediaPipe eye and iris connections](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py). Only timing, normalized eye features and a head pose estimate pass from the worker to the page. There is no audio, recording endpoint, profile store or message export.

Gaze calibration fits a regularized affine map to five stable fixation medians. Five separate visits check the map. The page reports median and largest error in normalized panel coordinates, signed horizontal and vertical bias, discarded sample fraction and elapsed time. It rejects weak geometry, median error above 10% or worst error above 16%. The observed worst error sets a buffer around the choice boundaries. Head movement, layout changes or tracking loss invalidate the result. These thresholds are experimental. If calibration fails, try blink scanning or manual typing.

The prototype takes the median of a steady open-eye window. It requires both eyes below 45% of their respective baselines to start a closure and both above 75% to reopen. It rejects overlapping practice durations, checks a new pair of samples and requires stable reopening and a cooldown. A gap over 180 ms during calibration or counting, prolonged closure, interrupted reopening, tracking loss or resize ends practice. These engineering settings may miss quick blinks and may exclude slower devices. No performance threshold has been validated on people.

## Checks and remaining evidence

- `npm test` exercises synthetic timing, the manual board, workspace and dashboard. `npm run test:vision` uses a generated Chrome video pattern with the real model and verifies permission handling, no-face behavior, track shutdown, mobile layout and local requests. It does not use the physical camera.
- `uv run --no-sync neurobridge data verify --expanded` checks the [EEG recording inventory](../datasets/README.md#verified-local-collection). EEG is independent of blink practice.
- Chrome tests inject synthetic observations for the three selection modes. Physical camera testing, participant validation and native Urdu review remain open. No participant observations were collected.
- Before relying on this prototype, evaluate voluntary gestures separately from reading, idle time, ordinary blinks, glasses, movement, light changes and tracking loss. Use the [study worksheet](communication-study.md) and [safety review](safety.md). Record coded attempt counts, misses, false activations per idle minute, dropout, time to stop, fatigue and preference with accessible consent. Keep raw video and personal messages out of the logs.
