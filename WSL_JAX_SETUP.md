# WSL JAX Environment Setup

This repository includes a WSL bootstrap flow for creating a JAX-capable virtual environment on WSL distros (Debian, Ubuntu, etc.).

## Prerequisite

Install a WSL distro first if not already present (example uses Debian):

```powershell
wsl --install -d Debian
```

Check installed distros:

```powershell
wsl -l -v
```

## Quick Start (from Windows PowerShell)

Run from the repository root:

```powershell
./scripts/setup_wsl_jax_venv.ps1 -Distro Debian -Mode cpu -VenvName .venv-wsl -InstallSystemDeps
```

For GPU-enabled JAX in WSL (requires NVIDIA drivers + CUDA-ready WSL stack):

```powershell
./scripts/setup_wsl_jax_venv.ps1 -Distro Debian -Mode gpu -VenvName .venv-wsl-gpu -InstallSystemDeps
```

## Direct Run Inside WSL

```bash
./scripts/setup_wsl_jax_venv.sh --cpu --venv .venv-wsl --install-system-deps
```

GPU mode:

```bash
./scripts/setup_wsl_jax_venv.sh --gpu --venv .venv-wsl-gpu --install-system-deps
```

## What The Script Does

1. Verifies it is running in WSL.
2. Optionally installs distro system dependencies via `apt`.
3. Creates a Python virtual environment.
4. Installs JAX + Flax + pytest.
5. Prints backend and available JAX devices.

## Running JaxECON Tests in WSL

```bash
source .venv-wsl/bin/activate
python -m pytest tests/test_actions.py tests/test_fow.py tests/test_combat.py -q
```
