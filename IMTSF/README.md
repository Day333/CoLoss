# IMTSF

| Item | Path |
|---|---|
| Raw data | `dataset/IMTS-datasets` |
| Aligned data for all four datasets | `dataset/imtsf-apn` |
| New aligned experiments | `runs/imtsf/apn-aligned` |

```bash
cd /path/to/CoLoss
python -m IMTSF.prepare --profile apn --dataset all --raw-root dataset/IMTS-datasets --output-root dataset/imtsf-apn
bash IMTSF/scripts/mse/final/run_cru.sh P12
bash IMTSF/scripts/dbloss/final/run_hipatch.sh USHCN
bash IMTSF/scripts/dbloss_coloss/final/run_cru.sh P12
bash IMTSF/scripts/coloss/final/run_patchgnn.sh HumanActivity
bash IMTSF/scripts/fredf/final/run_grud.sh P12
bash IMTSF/scripts/mse/final/run_grud.sh Seabirds
```

Preparation refuses to overwrite files. The aligned profile prepares all four
datasets: three APN adapters and the documented project Seabirds adapter. Five loss directories share the same model/data
presets and four model wrappers under `final`. `--dry-run` prints resolved settings
without training or creating a run.

| Dataset | Selected observation / prediction | Processing |
|---|---|---|
| P12 | 24 hours / 24 hours | Hourly dynamic measurements; global population standardization and strict +/-5 sigma mask; constant/all-missing channels removed (36 remain); sequential source-record split |
| HumanActivity | 2000 ms / 2000 ms | Nearest-ms repeated-tag means; raw coordinates; sequential record split followed by 4000 ms stride windows |
| USHCN | Cutoff 99.5 source units / next 100 timestamps | Provided masks and values; no second z-score; source-ID fold 0 with split seed 432; global time normalization |
| Seabirds | 100 min / 100 min | One window per bird; species-stratified 81/9/10 bird split; training-window-only scaling; timestamps divided by the 200min episode span |

P12 retains the explicitly selected 24h/24h task, with APN hourly resolution.
Five static descriptors are excluded at time zero; subsequent Weight measurements
remain dynamic. Constant MechVent is removed by APN's normalization/filter rule.
The P12 scaler follows APN by fitting all source records before splitting,
including held-out records. This scope is recorded in data/run metadata.
The old `project` profile retains training-only scaling and native timestamps.

HumanActivity includes a few late sensor records. Their timestamps and associated
values/masks are sorted together before causal modeling; the original APN parser
keeps their file order. This correction is recorded in prepared metadata.

The published APN P12 reader omits the last hour, loses the first observation
after an hour change, and has no TroponinI counter. The aligned parser corrects
these defects. Patient counts therefore need not match the upstream cache.

P12 and HumanActivity use two-stage sequential 90%/10% splits, approximately
81%/9%/10% after rounding by record count. HumanActivity splits records, not
people. USHCN uses APN's first random fold. Model training seed 2026 is independent
of these fixed splits. Exact IDs and omitted unusable records are saved per run.

| Model | Dataset | State / hidden dimension | Heads / layers / context patches | Batch | LR |
|---|---|---:|---|---:|---:|
| CRU | P12 | 20 / 50 | 20 bases, bandwidth 10 | 32 | 0.001 |
| CRU | HumanActivity | 20 / 50 | 15 bases, bandwidth 3 | 32 | 0.001 |
| CRU | USHCN | 10 / 50 | 15 bases, bandwidth 3 | 16 | 0.001 |
| GRU-D | P12, HumanActivity | 100 | - | 32 | 0.001 |
| GRU-D | USHCN | 100 | - | 16 | 0.001 |
| Hi-Patch | P12 | 128 | 2 / 2 / 4 | 64 | 0.0005 |
| Hi-Patch | HumanActivity | 64 | 8 / 2 / 4 | 32 | 0.001 |
| Hi-Patch | USHCN | 128 | 4 / 2 / 10 | 32 | 0.001 |
| PatchGNN | P12 | 64 | 1 / 1 / 6 | 32 | 0.001 |
| PatchGNN | HumanActivity | 64 | 1 / 1 / 10 | 32 | 0.001 |
| PatchGNN | USHCN | 64 | 1 / 1 / 15 | 16 | 0.001 |

Aligned runs use Adam, up to 300 epochs and patience 5. Script patch counts are
preserved when adapting to selected horizons. Seabirds adopts the USHCN model and
training presets as explicit project proxies: CRU/GRU-D/PatchGNN batch 16,
Hi-Patch batch 32, LR 0.001, 300 epochs and patience 5.
Existing
forecast wrappers, causal masks and padding corrections remain; models are not
byte-identical copies of APN. CRU/graph cores and source licenses are unchanged.

| Loss | Initialization |
|---|---|
| MSE | Observed future targets only |
| DBLoss | Per-channel tau 0.2; seasonal/trend uncertainty parameters zero |
| CoLoss | Learned global MSE/patch weights 0.4/0.6; patch length 12; up to 4096 sampled pairs |
| DBLoss + CoLoss | Original adaptive DBLoss plus 0.1 times CoLoss structural MAE; one full forecast patch per variable; up to 4096 sampled pairs |
| FreDF | Per-channel temporal/frequency uncertainty parameters zero (equal weights); DFT bins 0..floor(round(H/gap)/2) |

DBLoss uses continuous EMA `exp(-elapsed/tau)`, seasonal MSE and trend MAE,
combined per channel as `exp(-theta_s)*MSE_s+theta_s+exp(-theta_t)*MAE_t+theta_t`.
Tau is `softplus(raw_tau)+1e-4`; theta is clamped to [-10,10].
Aligned runs pass normalized query timestamps directly to DBLoss, default unit 1.
The old project profile retains context-duration normalization.
CoLoss retains native forecast offsets and training median gaps for masked
cross-variable time patches. Its two positive uncertainty weights are independent;
their sum need not be one. With no valid comparisons, the structural term and
regularizer are skipped. Loss parameters join Adam and are restored with best.pt.

FreDF keeps the original temporal MSE and frequency-domain MAE but replaces
the regular-grid rFFT by a non-uniform DFT of the zero-masked residual at native
forecast offsets: `X_k = sum_j r_j exp(-2*pi*i*k*t_j/H)`, k = 0..K. The gap is the
training median positive forecast gap (as CoLoss); H is the configured duration
window, or for count horizons the training median last offset plus one gap;
K = floor(round(H/gap)/2). On a complete regular grid this is exactly the rFFT,
and unknown labels, inserted missing rows and query padding contribute nothing.
The fixed temporal/frequency split is replaced by DBLoss-style per-channel
uncertainty weights, `exp(-a)*MSE_t+a+exp(-b)*MAE_f+b`, zero-initialized,
clamped to [-10,10] and averaged over labelled channels. `--freq-horizon`
overrides H; `--loss-time-unit` overrides the gap.

The project hybrid `dbloss_coloss` optimizes
`DBLoss + cv_aux_weight * cross_variable_patch_difference_MAE`. It adds only
CoLoss's structural term, with no additional raw MSE or CoLoss uncertainty
parameters. DBLoss's per-channel tau and seasonal/trend weights remain learned.
The coefficient defaults to 0.1;
`CV_AUX_WEIGHT` / `--cv-aux-weight` changes it. Zero gives exactly DBLoss and
skips pair sampling. Both CLI and wrappers default to `full` forecast patches;
`LOSS_PATCH_LEN=12` / `--loss-patch-len 12` selects elapsed-time patches.
DBLoss receives its existing normalized APN query clock (unit 1); CoLoss
receives native forecast offsets with a separate training-only median-gap unit.
`CV_TIME_UNIT` / `--cv-time-unit` overrides only the CoLoss clock reference;
`LOSS_TIME_UNIT` / `--loss-time-unit` overrides DBLoss's reference in the hybrid.
Both references, the coefficient, valid comparison count and learned DBLoss
parameters are recorded in run outputs. `CV_ALPHA`, `CV_BETA` and
`CV_WEIGHT_MODE` apply only to standalone CoLoss, not the hybrid.

Validation, early stopping and checkpoint selection always use observed-target
MSE. Labels and their masks never enter the forecasting model. Missing targets
and padding are excluded. MSE/MAE aggregate over observed entries. sMAPE/msMAPE
use TFB definitions in percent: denominators `abs(pred)+abs(true)` and
`max(abs(pred)+abs(true)+0.1,0.6)`, respectively, multiplied by 200.
Zero/zero contributes zero. Inverse-transformed metrics are also saved.
The unpublished AdaLoss irregular metric implementation is not assumed identical.

Every result records metric_units, distinguishing P12 global standardization from
native HumanActivity coordinates and provided USHCN values.

Checkpoints/results stay outside Git: best.pt, config.json, history.json,
metrics.json and learned loss parameters. Runs record code/config/data hashes,
preprocessing metadata and exact splits. The project profile remains available
for explicitly regenerated legacy data. Superseded experiment data/results are
removed when requested; result tables are reset before a new experiment batch.

Scripts accept PYTHON_BIN, DEVICE, SEED, DATA_PROFILE, IMTSF_DATA_ROOT,
IMTSF_RUN_ROOT, BATCH_SIZE, LEARNING_RATE, EPOCHS, PATIENCE and loss overrides.
`DATA_PROFILE=project` selects old data/settings. CLI `--model-config` merges
explicit dimensions onto dataset presets. Legacy CV_ALPHA/CV_BETA variables
and --cv-alpha/--cv-beta flags remain aliases for initial weights.

```bash
python -m IMTSF.run test --checkpoint /path/to/best.pt --device cuda:0
python -m unittest discover -s IMTSF/tests -t . -v
```

APN scripts use other horizons than
the supplied AdaLoss paper; AdaLoss does not publish a complete irregular pipeline.
This profile aligns available code at the selected project horizons and is not
an exact reproduction of AdaLoss Table IV.

Seabirds retains the publisher's 108 original bird trajectories and GPS channels
lat/lon/alt. Its publisher code implements classification, not AdaLoss forecasting.
Species stratification is adopted with forecasting split ratios; one fixed window
per bird and the minute interpretation are project choices. No additional outlier
filter or interpolation is introduced. The exact author window/split/normalization
remains unverified. All losses use identical selected data and model settings.
