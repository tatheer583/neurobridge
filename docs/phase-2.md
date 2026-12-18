# Phase 2 · Research baseline and regression checks

The standalone [communication board](../communicator/frontend/board.html) stays independent. It runs from a file, accepts manual input and has no connection to an EEG decoder. The dashboard is a local research simulator. This release adds no camera, caregiver messaging, cloud inference or live communication from EEG.

## Installation and stored results

The wheel includes a reviewed list of dataset descriptions, offline study summaries, figures and frontend files. Raw recordings and trained checkpoints stay outside the package. Source checkouts use the project directory as the workspace. Installed wheels use `~/.neurobridge`. Set `NEUROBRIDGE_DATA_DIR` to select another recording cache.

By default the dashboard shows the original reference studies. Each new `neurobridge train` run gets a UTC timestamp directory under `experiments/runs` in the workspace. The command may download recordings through MOABB. Use the replay and personalization commands for local-only analysis of the eight BNCI 008 files.

After a training run completes, the last step writes `manifest.json`. To review it, set `NEUROBRIDGE_RUN_ID` to that directory's name and restart the server. For example, in PowerShell from a source checkout, select the most recent complete run.

```powershell
$completed = Get-ChildItem -LiteralPath experiments/runs -Directory |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'manifest.json') } |
    Sort-Object Name -Descending | Select-Object -First 1
if ($completed) {
    $env:NEUROBRIDGE_RUN_ID = $completed.Name
    uv run neurobridge serve
}
```

Clear that environment variable and restart to restore the original view. Only EXP-01 and EXP-02 use the selected run. The ordered replay and personal calibration panels continue to display the reference cohort. Keep the generated files private, particularly subject-level CSVs and checkpoints.

## Interpreting EEG results

| Area | Behavior and evidence |
| --- | --- |
| Sample timing | Causal conversion uses a forward FIR filter. It retains its delay to avoid looking ahead. At 256 to 128 Hz the FIR adds 78.125 ms. At 250 to 125 Hz it adds 80 ms. The subsequent IIR filter has frequency-dependent delay. Revisit epoch windows and retrain models before comparing protocols. |
| Montage and units | MNE EEG inputs use volts and are converted to microvolts. The loader rejects missing or ambiguous selections. Cross-subject training checks channel order, rate and class names. Future rows include channel names. Earlier 64-channel PhysioNet rows cannot establish a 16-channel result. |
| BCI Competition III | The flash marker length identifies the sample axis. Unlabeled recordings can be inspected. Scoring needs ground truth. |
| Class identity | P300 annotation names are resolved before assigning class indices. Sidecars use MOABB event IDs. Verify any new data source against native labels and channel order. |
| Metrics | Missing evaluation classes produce an empty AUC with a reason. Summary tables show valid evaluations over total evaluations. Historical CSVs remain unchanged. New calibration plots apply the temperature from each fold before pooling. |
| Stream replay | The consumer returns only new EEG samples. An empty chunk means no new data. A gap or layout change requires disconnecting, resetting downstream state and reconnecting. Timing tests use an in-memory buffer. No hardware timing or marker synchronization has been demonstrated. Only stream recordings approved for the configured network. |

The historical EXP-01 filter settings predate the rate-conversion change. Do not use those settings as evidence of causal performance. EXP-03 and EXP-04 use their separate native-rate replay reader. The two supported BNCI cache layouts are `008-2014/A01.mat` through `A08.mat` and `nm000169/sourcedata/A01.mat` through `A08.mat`. Different copies of the same subject file fail the checksum comparison.

## Remaining work

- Verify SSVEP frequency order, rest markers and frequency response separately for each dataset before interpreting classifier scores.
- Keep untrusted model files out of the research loaders. Existing Torch and joblib checkpoint paths assume a trusted source.
- Validate live device provenance, clock synchronization, event alignment, loss recovery and user control before adding an EEG input mode.
- Evaluate later communication features with users, including accessible cancellation and separate, deliberate confirmation of each external action.

## Verification

Run the [repository checks](../README.md#check-the-code) and the [Chrome check](../communicator/README.md#browser-integration-test). The optional A01 smoke test reads the local file directly and skips when missing. The wheel test runs in isolation from the checkout with the development dependencies installed. Chrome checks offline direct-file composition and scanning, simulated proposal review, cancellation and unavailable AUC display. These checks do not establish clinical benefit.
