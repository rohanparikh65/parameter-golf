# Sweep And Launch Workflow

These helper scripts are for local iteration and remote execution only. They are not part of the submission artifact.

## Local Proxy Sweeps

Use the MLX path on Apple Silicon with a capped validation subset:

```bash
.venv/bin/python scripts/local_proxy_sweep.py \
  --script train_gpt_mlx.py \
  --run-prefix mlxproxy \
  --env ITERATIONS=40 \
  --env WARMUP_STEPS=2 \
  --env TRAIN_BATCH_TOKENS=8192 \
  --env VAL_BATCH_SIZE=65536 \
  --env VAL_MAX_TOKENS=1048576 \
  --sweep INT8_LOW_RANK_MAX_BYTES=0,64000,96000,128000 \
  --sweep INT8_LOW_RANK_CORRECTION_RANK=1,2
```

The script writes:
- `logs/<RUN_ID>.txt` from the trainer
- `logs/sweeps/<timestamp>_<prefix>.jsonl`
- `logs/sweeps/<timestamp>_<prefix>.csv`

The summary parser extracts:
- `final_int8_zlib_roundtrip_exact val_bpb`
- quantized artifact bytes
- selected low-rank count / bytes

For local proxy sweeps, compare runs by `final_val_bpb` first and `quantized_bytes` second.

## Remote 8xH100 Run

After SSHing into a machine with `8x H100 SXM`, clone the repo, make sure the published dataset/tokenizer are present, then run:

```bash
bash scripts/run_8xh100.sh
```

Useful overrides:

```bash
RUN_ID=sp1024_lowrank96k \
INT8_LOW_RANK_MAX_BYTES=96000 \
INT8_LOW_RANK_CORRECTION_RANK=1 \
bash scripts/run_8xh100.sh
```

Dry-run the full env without launching:

```bash
DRY_RUN=1 bash scripts/run_8xh100.sh
```

If the remote machine does not already have the published data:

```bash
DOWNLOAD_DATA=1 TRAIN_SHARDS=80 bash scripts/run_8xh100.sh
```

Leave `VAL_MAX_TOKENS=0` for any challenge-relevant remote run so validation stays challenge-correct.
