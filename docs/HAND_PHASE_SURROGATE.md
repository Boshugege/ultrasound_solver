# Hand Phase Surrogate

This document is the single current reference for the MANO hand-conditioned BEM response surrogate.

## Current Artifacts

```text
outputs/hand_phase_surrogate_mvp_v1
outputs/hand_phase_surrogate_mvp_train_nmse_v1
outputs/hand_phase_surrogate_v1_baseline
outputs/hand_phase_surrogate_mvp_train_v2
outputs/hand_phase_surrogate_bem_trajectory_v1
```

- `hand_phase_surrogate_mvp_v1`: completed MVP dataset.
- `hand_phase_surrogate_mvp_train_nmse_v1`: v1 vector-decoder training run using normalized complex loss.
- `hand_phase_surrogate_v1_baseline`: preserved `best.pt` and metrics from the v1 baseline.
- `hand_phase_surrogate_mvp_train_v2`: recommended v2 emitter-conditioned training output.
- `hand_phase_surrogate_bem_trajectory_v1`: current realtime-BEM block dataset output.

Generated smoke runs, old raw-MSE runs, pilot reports, paper translations, poster exports, COMSOL scratch outputs, and debug caches are intentionally not kept in the repo workspace.

## Dataset

Current dataset generation principle:

```text
fixed hand articulation -> rigid pose variants -> ordered target trajectory -> realtime FocusSession BEM -> complex response H[target, emitter]
```

The recommended dataset uses ordered target trajectories:

```text
--target-mode trajectory
```

This is different from independent uniform targets. In trajectory mode, targets are stored in path order and the generator calls `FocusSession.response_row(..., slot=0)` repeatedly, so the BEM solve can warm-start from the previous moving target. The legacy samplers are still available explicitly:

```text
--target-mode uniform
--target-mode mixed
```

Recommended generation template:

```powershell
C:\Users\Admin\miniconda3\envs\srt\python.exe scripts\hand_dataset\generate_mano_bem_dataset.py `
  --output-dir outputs\hand_phase_surrogate_bem_trajectory_v1 `
  --articulations 256 `
  --rigid-variants-per-articulation 16 `
  --targets-per-variant 128 `
  --num-shapes 64 `
  --seed 20261113 `
  --teacher-backend focus_session `
  --teacher-profile pilot `
  --obstacle-remesh `
  --bem-elements-per-wavelength 4.0 `
  --target-mode trajectory `
  --max-bem-elements 22000 `
  --slow-articulation-seconds 120 `
  --stop-on-error
```

This block layout is intentional:

```text
256 articulations * 16 rigid variants * 128 targets = 524,288 labels
```

It matches the real-time BEM usage pattern: expensive surface setup is paid once per articulation, while rigid variants reuse the same surface topology through `FocusSession.set_surface(..., rigid_motion=True)`.

Generation guards:

```text
--max-bem-elements 22000
--slow-articulation-seconds 120
```

These guards do not change the teacher definition. They skip pathological articulations whose remeshed surface is too large, whose early variants are too slow for batch generation, whose realtime half-precision BEM assembly is numerically invalid, or whose response solve still produces non-finite GMRES values after fallback. Skipped articulations are recorded in `skipped_articulations.jsonl`, and resume runs will skip their remaining rigid variants.

GPU memory guard (8 GB laptop GPU): the half-precision obstacle path keeps the complex64 obstacle matrix (`8 n^2` bytes) plus two float16 half matrices (`4 n^2` bytes), so the core peak is about `12 n^2` bytes before assembly temporaries and BlockJacobi buffers. For example `n = 25409` needs about 7.7 GB of core arrays and raises `OutOfMemoryError` on an 8 GB GPU; `n = 22000` stays around 5.8 GB. If the GPU still runs out of memory at assembly or GMRES time, the generator now catches the error, records skip reason `gpu_out_of_memory`, frees the CuPy memory pool, and continues with the next articulation instead of aborting the run.

Numerical stability note:

```text
Large lambda/4 remeshed hands can overflow the realtime half-precision matrix product if the fixed half scale is too high.
RigidBEM therefore keeps the realtime half-storage path, but lowers the half scale automatically when needed.
This does not switch the teacher to the slower high-precision offline BEM path.
```

Current block dataset progress is recorded in:

```text
outputs/hand_phase_surrogate_bem_trajectory_v1/progress.json
```

Archived MVP dataset status:

```text
geometries: 8000 / 8000
labels:     1,024,000
failures:   0
```

Split:

```text
train:      6500 geometries
validation:  750 geometries
test_id:     750 geometries
test_ood:      0 geometries
```

Each `.npz` sample is geometry-level and contains:

| Field | Shape | Meaning |
|---|---:|---|
| `shape_beta` | `(10,)` | MANO shape coefficients |
| `hand_pose` | `(45,)` | MANO hand pose parameters |
| `root_rotation` | `(3,)` | global hand rotation |
| `root_translation_m` | `(3,)` | global hand translation in meters |
| `target_world_m` | `(128, 3)` | target positions |
| `articulation_index` | scalar | fixed hand articulation block index |
| `rigid_variant_index` | scalar | rigid pose variant within the articulation block |
| `target_category` | `(128,)` | sampling source label; all trajectory-mode rows use the trajectory category |
| `response_real` | `(128, 256)` | strict BEM response real part |
| `response_imag` | `(128, 256)` | strict BEM response imaginary part |

`target_category` is not used by the default network because it describes sampling policy rather than acoustic physics. For the current trajectory-mode dataset it is retained only for schema compatibility.

## Model

Detailed architecture notes are maintained in [`HAND_PHASE_SURROGATE_ARCHITECTURE.md`](HAND_PHASE_SURROGATE_ARCHITECTURE.md).

All current surrogate variants predict an additive correction to the analytic free-field response:

```text
H_pred = H_free + Delta H_pred
phase  = -arg(H_pred)
```

Where:

- `H_free`: analytic point-source free-field response.
- `Delta H_pred`: neural prediction of the hand-induced residual.
- `H_pred`: predicted strict-BEM response used for phase-only control.

### v2: Emitter-Conditioned Residual Surrogate

The recommended architecture is `emitter_v2`. It predicts one complex residual for each `(target, emitter)` pair instead of decoding a 256-channel vector at once.

Inputs:

```text
hand geometry:      shape_beta, hand_pose, root_rotation, root_translation_m
target absolute:    target_world_m
target relative:    target_world_m - root_translation_m
emitter relative:   emitter_center_m - root_translation_m
free-field scalar:  H_free[target, emitter]
```

Output:

```text
Delta H_pred[target, emitter] in C
```

```mermaid
flowchart LR
    HAND["shape_beta, hand_pose,<br/>root_rotation, root_translation"]
    TARGET["target_world_m"]
    ROOT["root_translation_m"]
    EMITTER["emitter_center_m"]
    ARRAY["array metadata<br/>emitter centers, amplitudes"]

    HAND --> GE["Geometry Encoder<br/>MLP + residual blocks"]
    GE --> G["geometry latent g"]

    TARGET --> ABS["absolute target xyz"]
    TARGET --> RELT["target - root translation"]
    ROOT --> RELT
    EMITTER --> RELE["emitter - root translation"]
    ROOT --> RELE
    ABS --> CFF["Fourier Features"]
    RELT --> CFF
    RELE --> CFF
    CFF --> CE["Coordinate Encoder<br/>MLP + residual blocks"]
    CE --> C["coordinate latent c"]

    TARGET --> FREE["Free-field Branch"]
    ARRAY --> FREE
    FREE --> HF["H_free"]

    G --> CAT["concat(g, c, real(H_free_i), imag(H_free_i))"]
    C --> CAT
    HF --> CAT
    CAT --> DEC["Emitter Residual Decoder"]
    DEC --> DH["Delta H_pred[target, emitter]"]

    HF --> ADD["add"]
    DH --> ADD
    ADD --> HP["H_pred"]
    HP --> PH["phase = -arg(H_pred)"]

    BEM["Strict BEM label H_bem"] -. loss .-> HP
```

Default v2 configuration:

| Parameter | Default |
|---|---:|
| `geometry_dim` | `61` |
| `geometry_latent_dim` | `256` |
| `coordinate_latent_dim` | `192` |
| `hidden_dim` | `512` |
| `num_emitters` | `256` |
| `coordinate_fourier_bands` | `8` |
| `geometry_blocks` | `4` |
| `coordinate_blocks` | `3` |
| `decoder_blocks` | `5` |
| `emitter_chunk_size` | `64` |

### v1: Vector Residual Baseline

The v1 baseline uses `--architecture vector_v1` and decodes a full 256-emitter residual vector per target:

```text
concat(g, t, real(H_free), imag(H_free)) -> Delta H_pred[256]
```

It is preserved as a baseline because it overfits small samples but plateaus on validation:

```text
validation NMSE:      about 0.61
validation phase MAE: about 1.11 rad
```

The v2 design was introduced because the response depends explicitly on emitter position and target position relative to the hand.

## Training

Main entry point:

```text
scripts/hand_dataset/train_hand_phase_surrogate.py
```

Recommended current command:

```powershell
C:\Users\Admin\miniconda3\envs\srt\python.exe scripts\hand_dataset\train_hand_phase_surrogate.py `
  --dataset-dir outputs\hand_phase_surrogate_mvp_v1 `
  --output-dir outputs\hand_phase_surrogate_mvp_train_v2 `
  --epochs 300 `
  --batch-size 4 `
  --target-subsample 64 `
  --lr 2e-4 `
  --device cuda `
  --architecture emitter_v2 `
  --complex-loss nmse `
  --phase-weight 0.2 `
  --log-amplitude-weight 0.05 `
  --dropout 0.05 `
  --emitter-chunk-size 64 `
  --progress-every 100 `
  --progress-seconds 10
```

Resume:

```powershell
--resume latest
```

Training output files:

```text
run_config.json
metrics.jsonl
metrics_table.tsv
latest.pt
best.pt
epoch_XXXX.pt
training_curves.png
```

## Metrics Plot

```powershell
C:\Users\Admin\miniconda3\envs\srt\python.exe scripts\hand_dataset\plot_hand_phase_training_metrics.py `
  --run-dir outputs\hand_phase_surrogate_mvp_train_v2 `
  --svg
```

The plot script deduplicates repeated epochs after resume and keeps the last record for each epoch.

## Current Lessons

- Raw complex MSE overfits early and is dominated by rare high-amplitude labels.
- Use `--complex-loss nmse` as the current default training objective.
- Judge runs primarily by validation `complex_nmse` and `phase_mae_rad`, not by raw `total` alone.
- v1 validation curves show that vector decoding is not enough for robust generalization.
- v2 adds relative target encoding and emitter-conditioned decoding as the current mainline.

