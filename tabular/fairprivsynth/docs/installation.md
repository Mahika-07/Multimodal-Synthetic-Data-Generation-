# Installation and environment setup

**Type: tutorial.** This page installs FairPrivSynth step by step, including for readers who have never installed a
Python library from GitHub. If you already work with Python virtual environments, jump to
[Quick install](#quick-install).

## Quick install

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu        # optional: small CPU-only PyTorch
python -m pip install "fairprivsynth[plots] @ git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"
python -c "import fairprivsynth; print(fairprivsynth.__version__)"
```

Requirements: Python **3.10 to 3.13**, Git (for installing from GitHub), about 1 GB of disk space for PyTorch's CPU
build (several GB for a GPU build). No GPU is needed.

## Step by step

### 1. Open a terminal

A **terminal** (command line) is a window where you type commands instead of clicking.

* **Windows:** press the Windows key, type `PowerShell`, open *Windows PowerShell*.
* **macOS:** press Cmd + Space, type `Terminal`, press Enter.
* **Linux:** open your distribution's *Terminal* application (often Ctrl + Alt + T).

Commands on this page are typed into that window, followed by Enter. [cli.md](cli.md#terminal-basics) explains how to
move between folders.

### 2. Check that Python is installed and which version

**Python** is the programming language FairPrivSynth is written in. Each Python version can run only libraries built
for it, and FairPrivSynth (and PyTorch, which it uses) supports Python 3.10, 3.11, 3.12 and 3.13.

| Windows | macOS / Linux |
|---|---|
| `py --version` (or `python --version`) | `python3 --version` |

The answer looks like `Python 3.12.4`. If the command is not found, or the version is below 3.10 or above 3.13,
install a supported version from [python.org/downloads](https://www.python.org/downloads/). On Windows, tick
**"Add python.exe to PATH"** in the installer. On macOS you can also use the python.org installer; on Linux use
your package manager (for example `sudo apt install python3 python3-venv` on Ubuntu).

> On Windows use `py` where this page writes `python`, if `python` opens the Microsoft Store or is not found. On
> macOS and many Linux systems use `python3` and `pip3` where this page writes `python` and `pip`, **until you have
> activated the virtual environment** (step 4); inside it, `python` works everywhere.

### 3. Check that Git is installed

FairPrivSynth is installed directly from its GitHub repository, which needs **Git**.

```bash
git --version
```

If it is missing: Windows, install from [git-scm.com](https://git-scm.com/download/win); macOS, run
`xcode-select --install`; Linux, `sudo apt install git` (or your distribution's equivalent).

### 4. Create and activate a virtual environment

A **virtual environment** is a private folder of Python packages for one project. It keeps FairPrivSynth and its
dependencies separate from other projects and from the Python your system uses, so installing or upgrading one
project cannot break another. It is strongly recommended.

Go to the folder where you want to work (see [cli.md](cli.md#terminal-basics)), then:

| | Windows (PowerShell) | macOS / Linux |
|---|---|---|
| create (once) | `py -m venv .venv` | `python3 -m venv .venv` |
| activate (every new terminal) | `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| leave it | `deactivate` | `deactivate` |

After activation the prompt starts with `(.venv)`. Everything you install now goes into `.venv`. On Windows, if
PowerShell refuses to run the activation script ("running scripts is disabled on this system"), run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again, or use the classic Command Prompt with
`.venv\Scripts\activate.bat`.

Then update the installer itself:

```bash
python -m pip install --upgrade pip
```

`pip` is Python's package installer. Writing `python -m pip` makes sure the `pip` of the active environment is used.

### 5. Decide: CPU or GPU

FairPrivSynth trains its models with **PyTorch**, a machine-learning library.

* A **CPU** is your computer's normal processor. It is enough for FairPrivSynth: the tutorial dataset of 1,000 rows
  trains in seconds, and tables of tens of thousands of rows in minutes.
* A **GPU** (an NVIDIA graphics card with CUDA) can speed up training of the neural-network backend on large
  tables. It is **not required**, the copula backend never uses it, and GPU runs are not bit-for-bit reproducible
  ([reproducibility.md](reproducibility.md)). GPU execution is not covered by the project's tests.

`pip` installs the default PyTorch build for your system. On Linux that default includes large GPU (CUDA) libraries
of several GB, even on computers without a GPU. To avoid this, install PyTorch **before** FairPrivSynth with the
command from [pytorch.org/get-started](https://pytorch.org/get-started/locally/), for example:

```bash
# CPU only (small download; enough for this library). Recommended unless you know you want the GPU.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# a specific CUDA build (example: CUDA 12.4 wheels; pick the one matching your NVIDIA driver)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

On Windows and macOS the default `pip install torch` is already CPU-sized (macOS has no CUDA builds), so this step
is optional there.

With the default `SynthConfig(device="auto")` the VAE trains on a CUDA GPU when PyTorch can see one, and on the CPU
otherwise. `SynthConfig(device="cpu")` forces the CPU.

### 6. Install FairPrivSynth

```bash
python -m pip install "git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"
```

This downloads the library and its core dependencies (NumPy, pandas, scikit-learn, SciPy, PyTorch, joblib) into the
active environment. It takes one to a few minutes. The quotes are needed in some terminals.

To include figures in reports (recommended), install with the `plots` extra instead:

```bash
python -m pip install "fairprivsynth[plots] @ git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"
```

### 7. Verify the installation

```bash
python -c "import fairprivsynth; print(fairprivsynth.__version__)"
fairprivsynth --help
```

The first command prints the version, for example `0.6.0`. The second lists the command-line commands. Then try the
[Getting started](getting_started.md) tutorial, or, from a clone of the repository, `python examples/basic_usage.py`
(about 10 seconds).

## Optional extras

Extras are optional groups of additional packages, written in square brackets after the package name. Several can be
combined: `fairprivsynth[plots,explain]`.

| Extra | Installs | Needed for |
|---|---|---|
| `plots` | `matplotlib`, `networkx` | figures in saved reports and `fairprivsynth.plotting` (recommended) |
| `explain` | `shap` | SHAP explanations of the results (`EvaluationConfig.explain`, `run_experiment(explain=True)`, `--explain`) |
| `datasets` | `ucimlrepo` | `fairprivsynth.loaders` functions that download UCI datasets |
| `dev` | `pytest`, `pytest-cov`, `ruff`, `build`, `twine`, `matplotlib`, `shap` | running tests, linting, building distributions |

```bash
python -m pip install "fairprivsynth[datasets,plots,explain] @ git+https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git"
```

Without `plots`, reports are written without figures; without `explain`, the explanation section says that `shap`
is missing. Nothing is downloaded at runtime unless you call one of the benchmark dataset loaders.

## Core dependencies

Installed automatically: NumPy (≥ 1.23, < 3), pandas (≥ 1.5, < 4), scikit-learn (≥ 1.2, < 2), SciPy (≥ 1.9, < 2),
PyTorch (≥ 2.1, < 3) and joblib (≥ 1.2). The lower bounds come from earlier development; only recent compatible
versions were tested, so very old combinations are untested. The library is tested on Python 3.10 to 3.13 on Linux;
releases before 0.6.0 declared Python 3.9 but were never tested on it.

## Development installation

For changing the library or running its tests:

```bash
git clone https://github.com/Mahika-07/Multimodal-Synthetic-Data-Generation-.git
cd FairPrivSynth
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, see step 5
python -m pip install -e ".[dev]"        # -e: "editable", code changes take effect without reinstalling
python -m pytest -q -m "not slow"        # fast test suite
python -m pytest -q                      # full suite, including slow end-to-end tests (several minutes)
fairprivsynth --version
```

## Common installation problems

| Symptom | Cause | Solution |
|---|---|---|
| `python` / `py` / `python3`: command not found | Python not installed, or not on the PATH | install from python.org; on Windows tick "Add python.exe to PATH", or use `py` |
| `python` opens the Microsoft Store (Windows) | the Store alias is active | use `py`, or disable the alias in *Settings → Apps → Advanced app settings → App execution aliases* |
| `ERROR: Package 'fairprivsynth' requires a different Python` | Python version below 3.10 | install Python 3.10 to 3.13 and create the environment with it |
| `No matching distribution found for torch` | Python version newer than PyTorch supports, or a 32-bit Python | use Python 3.10 to 3.13, 64-bit |
| `git` not found / `Cannot find command 'git'` | Git missing | install Git (step 3), open a new terminal |
| `error: externally-managed-environment` (Linux, Homebrew Python) | installing into the system Python is blocked | create and activate a virtual environment (step 4) |
| The PyTorch download is several GB on Linux | the default PyTorch build includes CUDA | install the CPU build first (step 5) |
| `fairprivsynth: command not found` after installing | the environment is not active in this terminal | activate it (step 4), or run `python -m fairprivsynth.cli --help` |
| Activation refused in PowerShell | script execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or `.venv\Scripts\activate.bat` in Command Prompt |
| SSL or proxy errors while downloading | a corporate network intercepts HTTPS | ask your IT department for the proxy settings (`pip install --proxy ...`) |
| `ImportError: pip install 'fairprivsynth[datasets]'` | a dataset loader without its extra | install the `datasets` extra |
| Reports have no figures | matplotlib is missing | install the `plots` extra |

More problems and their fixes: [troubleshooting.md](troubleshooting.md) and the [FAQ](faq.md).
