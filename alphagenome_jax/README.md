# AlphaGenome/AlphaGenome_reseaerch/AlphaGenome_ft

This README documents a reproducible workflow for building a Python virtual environment on Stanford Sherlock that supports:

- `alphagenome`
- `alphagenome_research`
- `alphagenome_ft`
- JAX with local CUDA
- TensorFlow
- common AlphaGenome-related dependencies

The workflow is designed for Sherlock's HPC environment, where source builds from `pip` can fail because of compiler/toolchain incompatibilities. The guiding principle is:

> Prefer binary wheels whenever possible, manually stage fragile dependencies, and only let `pip` resolve dependencies when it is safe to do so.

---

## 1. Start an interactive GPU development session

Request a GPU development node:

```bash
salloc -c 2 --mem=16G --gpus=1 --partition=dev -t 2:00:00
```

This is useful because the environment should be built and smoke-tested in a context where CUDA/JAX/TensorFlow can see a GPU.

---

## 2. Load required Sherlock modules

Load Python, CUDA, and cuDNN:

```bash
ml python/3.12.1
ml cuda/12.8.0
ml cudnn/9.14.0
```

Optional but recommended: record the module state for reproducibility.

```bash
ml list
which python3
python3 --version
```

---

## 3. Create and activate the virtual environment

```bash
python3 -m venv /oak/stanford/groups/akundaje/isvock/venvs/alphagenome-research

source /oak/stanford/groups/akundaje/isvock/venvs/alphagenome-research/bin/activate
```

This workflow intentionally uses a `venv` rather than conda so that `pip` fully owns the Python environment. This makes it easier for `pip` to install, upgrade, uninstall, and track metadata consistently.

Check that the active interpreter is the one inside the virtual environment:

```bash
which python3
python3 -m pip --version
```

---

## 4. Upgrade pip/build tools

```bash
python3 -m pip install --upgrade pip setuptools wheel
```

---

## 5. Install fragile numerical dependencies first

Install `scipy` and `ml-dtypes` from binary wheels only:

```bash
python3 -m pip install --only-binary=:all: "scipy==1.12.0" "ml-dtypes==0.5.0"
```

The `--only-binary=:all:` flag prevents `pip` from trying to build packages from source. On Sherlock, accidental source builds are a common source of failures.

---

## 6. Install JAX with local CUDA support

```bash
python3 -m pip install "jax[cuda12-local]==0.7.0"
```

This assumes CUDA is being supplied by the loaded Sherlock CUDA module rather than by a bundled CUDA package.

---

## 7. Install h5py

```bash
python3 -m pip install --only-binary=:all: "h5py==3.12.1"
```

---

## 8. Install TensorFlow

```bash
python3 -m pip install --only-binary=:all: "tensorflow==2.18.1"
```

---

## 9. Pre-install AlphaGenome dependencies except PyRanges

Install most AlphaGenome dependencies from binary wheels where possible:

```bash
python3 -m pip install --only-binary=:all: \
  absl-py \
  anndata \
  einshape \
  "etils[epath]" \
  huggingface_hub \
  jaxtyping \
  kagglehub \
  pandas \
  pyBigWig \
  pyarrow \
  pyfaidx \
  immutabledict \
  intervaltree \
  matplotlib \
  seaborn \
  zstandard \
  typeguard \
  typing_extensions \
  tqdm \
  "protobuf>=5.28.3" \
  "grpcio>=1.67.1"
```

---

## 10. Install PyRanges in staged steps

`pyranges` needs special handling. Installing it in a single `pip` call with `--only-binary=:all:` can fail because of issues resolving/installing compatible `sorted-nearest` wheels.

Install it in stages:

```bash
python3 -m pip install cython
python3 -m pip install "sorted-nearest>=0.0.41"
python3 -m pip install "pyranges==0.1.4"
```

---

## 11. Install JAX ecosystem dependencies

```bash
python3 -m pip install --only-binary=:all: chex dm-haiku optax orbax
```

---

## 12. Install AlphaGenome without dependencies

```bash
python3 -m pip install --no-deps alphagenome
```

The `--no-deps` flag is intentional. At this point, the required dependencies have been manually installed in a controlled order. This avoids letting `pip` perform a fresh dependency solve that may trigger problematic installs or incompatible upgrades.

---

## 13. Clone and install AlphaGenome Research

Clone the repository:

```bash
git clone https://github.com/google-deepmind/alphagenome_research.git
```

Install it in editable mode without dependencies:

```bash
python3 -m pip install --no-deps -e ./alphagenome_research
```

Again, `--no-deps` is intentional because dependencies have already been staged manually.

---

## 14. Install AlphaGenome-FT

```bash
python3 -m pip install alphagenome_ft
```

---

## 15. Validate the installation

### Check package metadata consistency

```bash
python3 -m pip check
```

### Save an environment manifest

```bash
python3 -m pip freeze > pip-freeze.txt
python3 -m pip freeze --all > pip-freeze-all.txt
```

### Test JAX GPU visibility

```bash
python3 - <<'PY'
import jax

print("JAX version:", jax.__version__)
print("Devices:", jax.devices())

assert any(d.platform == "gpu" for d in jax.devices()), "No GPU detected by JAX"
print("JAX GPU test passed")
PY
```

### Test TensorFlow import and GPU visibility

```bash
python3 - <<'PY'
import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
print("TensorFlow import test passed")
PY
```

### Test AlphaGenome imports

```bash
python3 - <<'PY'
import alphagenome
import alphagenome_ft

print("AlphaGenome import OK")
print("AlphaGenome-FT import OK")
PY
```

If using `alphagenome_research` directly, add a smoke test for the specific modules/scripts you expect to use.

---

## 16. Suggested activation script

Create a small helper script, for example `activate_alphagenome_research.sh`:

```bash
#!/usr/bin/env bash

ml python/3.12.1
ml cuda/12.8.0
ml cudnn/9.14.0

source /oak/stanford/groups/akundaje/isvock/venvs/alphagenome-research/bin/activate

which python3
python3 --version
python3 -m pip --version
```

Then activate with:

```bash
source activate_alphagenome_research.sh
```

---

## 17. Why this workflow is structured this way

### Use `venv`, not conda

This environment uses a Python `venv` so that `pip` fully owns the installed packages. Mixing conda-installed and pip-installed packages can sometimes make it harder for `pip` to accurately upgrade, uninstall, or reason about installed package metadata.

### Prefer binary wheels

Many bioinformatics and scientific Python packages include compiled extensions. On Sherlock, source builds can fail because `pip` may try to compile packages using an old or incompatible system compiler/toolchain.

Using:

```bash
python3 -m pip install --only-binary=:all: <package>
```

forces `pip` to use wheels and fail early if no compatible wheel exists.

### Stage fragile packages manually

Some packages require special handling because a normal dependency solve can choose a bad path. `pyranges` / `sorted-nearest` is the key example in this environment.

### Use `--no-deps` for fragile root packages

For `alphagenome` and `alphagenome_research`, dependencies are installed manually first. Then the root packages are installed with:

```bash
python3 -m pip install --no-deps ...
```

This prevents `pip` from re-solving the dependency tree and disturbing the carefully staged environment.

---

## 18. Troubleshooting notes

### If `pip` tries to compile something from source

Prefer to stop and ask why. On Sherlock, accidental source builds are often a sign that:

- no compatible wheel exists for the current Python version,
- a dependency version is too old/new,
- the install command allowed source builds,
- or `pip` resolved to an unexpected package version.

Try:

```bash
python3 -m pip install --only-binary=:all: <package>
```

to force a binary-wheel-only install and reveal whether a compatible wheel exists.

### If a package cannot be found with `--only-binary=:all:`

Possible solutions:

1. Try a different package version.
2. Try a different Python version.
3. Pre-install a dependency manually.
4. Use a Sherlock module that provides the dependency.
5. Build in a container.
6. Build a wheel elsewhere and install the wheel on Sherlock.

### If JAX cannot see the GPU

Check:

```bash
nvidia-smi
ml list
python3 - <<'PY'
import jax
print(jax.devices())
PY
```

Make sure the CUDA and cuDNN modules were loaded before activating/running the environment.

### If TensorFlow or JAX causes CUDA/cuDNN warnings

Some warnings may be benign, especially if imports succeed and the GPU is visible. The important test is whether the relevant framework can actually see and use the GPU.

### If `pip check` reports conflicts

Do not ignore conflicts by default. Conflicts often indicate that a later install upgraded or downgraded something important. Compare against `pip-freeze.txt` from a known-good environment.

---

## 19. Full install script

A full scripted version of the workflow:

```bash
#!/usr/bin/env bash
set -euo pipefail

ENV_PATH="/oak/stanford/groups/akundaje/isvock/venvs/alphagenome-research"

ml python/3.12.1
ml cuda/12.8.0
ml cudnn/9.14.0

python3 -m venv "$ENV_PATH"
source "$ENV_PATH/bin/activate"

python3 -m pip install --upgrade pip setuptools wheel

python3 -m pip install --only-binary=:all: "scipy==1.12.0" "ml-dtypes==0.5.0"

python3 -m pip install "jax[cuda12-local]==0.7.0"

python3 -m pip install --only-binary=:all: "h5py==3.12.1"

python3 -m pip install --only-binary=:all: "tensorflow==2.18.1"

python3 -m pip install --only-binary=:all: \
  absl-py \
  anndata \
  einshape \
  "etils[epath]" \
  huggingface_hub \
  jaxtyping \
  kagglehub \
  pandas \
  pyBigWig \
  pyarrow \
  pyfaidx \
  immutabledict \
  intervaltree \
  matplotlib \
  seaborn \
  zstandard \
  typeguard \
  typing_extensions \
  tqdm \
  "protobuf>=5.28.3" \
  "grpcio>=1.67.1"

python3 -m pip install cython
python3 -m pip install "sorted-nearest>=0.0.41"
python3 -m pip install "pyranges==0.1.4"

python3 -m pip install --only-binary=:all: chex dm-haiku optax orbax

python3 -m pip install --no-deps alphagenome

if [ ! -d alphagenome_research ]; then
  git clone https://github.com/google-deepmind/alphagenome_research.git
fi

python3 -m pip install --no-deps -e ./alphagenome_research

python3 -m pip install alphagenome_ft

python3 -m pip check

python3 -m pip freeze > pip-freeze.txt
python3 -m pip freeze --all > pip-freeze-all.txt

python3 - <<'PY'
import jax
print("JAX version:", jax.__version__)
print("Devices:", jax.devices())
assert any(d.platform == "gpu" for d in jax.devices()), "No GPU detected by JAX"
print("JAX GPU test passed")
PY

python3 - <<'PY'
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
print("TensorFlow import test passed")
PY

python3 - <<'PY'
import alphagenome
import alphagenome_ft
print("AlphaGenome import OK")
print("AlphaGenome-FT import OK")
PY
```

---

## 20. General rule for future Sherlock Python environments

For complex scientific Python environments on Sherlock:

1. Start from a clean `venv`.
2. Load explicit modules.
3. Upgrade `pip`, `setuptools`, and `wheel`.
4. Install fragile compiled dependencies first.
5. Use `--only-binary=:all:` aggressively.
6. Avoid accidental source builds.
7. Manually stage known problematic dependencies.
8. Use `--no-deps` for root packages when dependency resolution is known to be dangerous.
9. Run `pip check`.
10. Save `pip freeze` and module state.
11. Add smoke tests for the actual workload.

This turns a fragile one-off installation into a reproducible environment recipe.
