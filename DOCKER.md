# Running in Docker

The image covers calibration, evaluation, the sweep, the harder-scan test, and the unit tests. Scans, checkpoints, and artifacts are mounted at run time and stay out of the image. The final test on new patients runs on the host, since its scans lie outside the mounted folders. Training also belongs there, because a container on a Mac cannot reach the Apple GPU and falls back to the CPU.

## Before running

The compose file expects the M4Raw `.h5` files under `data/` and the trained weights at `checkpoints/reconstructor/best.pt`.

## Commands

```bash
docker compose build
docker compose run --rm test        # unit tests
docker compose run --rm app         # device check
docker compose run --rm calibrate   # tolerances and gate, writes checkpoints/gate.json
docker compose run --rm eval        # report and artifacts/recon_panel.png
docker compose run --rm sweep       # tolerance sweep and resampling
docker compose run --rm stress      # gate on harder scans
```

Calibration comes before `eval` and `stress`, which read the saved gate. Running `calibrate` replaces `checkpoints/gate.json` on the host, and the `eval`, `sweep`, and `stress` stages replace their files in `artifacts/`.

## Notes

The container and the native CI job both read import paths from `pytest.ini`, which sets `pythonpath = src data evaluation`. The workflow in `.github/workflows/docker-image.yml` builds the image and runs the tests inside it.

Files written on a plain Linux host belong to root. Adding `user: "${UID}:${GID}"` to the shared block of `docker-compose.yml`, with both variables exported, keeps them under the current user.

Dependencies have lower bounds and are not pinned, which means that two builds can contain different versions.

## CUDA hosts

The code selects CUDA automatically. A GPU image needs the CPU wheel index in the Dockerfile replaced with the [PyTorch index](https://pytorch.org/get-started/locally/) that matches the driver, and the host needs the NVIDIA Container Toolkit. The commands below have not been tested as part of this project.

```bash
docker build -t risk-controlled-mri:cuda .
docker run --rm --gpus all --shm-size 2g \
  -v "$PWD/data:/app/data" -v "$PWD/checkpoints:/app/checkpoints" \
  risk-controlled-mri:cuda python src/train.py
```
