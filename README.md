# EGKD — Efficient Graph Knowledge Distillation for Key Node Identification

EGKD trains a GraphSAGE teacher and distills its ranking into a smaller student for identifying influential nodes. This repository provides the code, inputs, and saved predictions for the paper's eight-network main experiment.

## Assemble the reproduction package

Download the four ZIP files from the repository root into the same directory:

| Archive | Contents |
| --- | --- |
| [EGKD_GitHub.zip](./EGKD_GitHub.zip) | EGKD code, configurations, eight graphs, and 56 SIR reference label files |
| [baseline_reproduction.zip](./baseline_reproduction.zip) | Code and required inputs for the 15 baseline methods |
| [main_results.zip](./main_results.zip) | 280 saved EGKD predictions, the baseline prediction index, and reference metric tables |
| [baseline_predictions.zip](./baseline_predictions.zip) | Saved baseline predictions used for the paper's comparisons |

With Python 3.9 installed, assemble the package and enter its root:

```sh
python -m zipfile -e EGKD_GitHub.zip .
python -m zipfile -e baseline_reproduction.zip EGKD_GitHub
python -m zipfile -e main_results.zip EGKD_GitHub
python -m zipfile -e baseline_predictions.zip EGKD_GitHub
cd EGKD_GitHub
```

## Install and reproduce

The package was tested with Python 3.9.23 and PyTorch 2.8.0. For CPU evaluation, run:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python tools/reproduce_main.py
```

For training with the CUDA 12.8 PyTorch build, use `https://download.pytorch.org/whl/cu128` in the first command. Run the remaining commands from `EGKD_GitHub/`.

The reproduction script recomputes Kendall’s τ-b, Jaccard@K, linear-gain NDCG@K, and Imprecision@K from the archived predictions and SIR labels. It checks the computed values against the published tables and writes per-seed and summary CSVs plus four PDF and PNG figures to `runs/reproduced_main/`. The Kendall plot covers seven propagation conditions. The Top-K plots use β/βth = 1.25 and K = 10, 20, …, 100. GRHCL exceeded GPU memory on Twitter, so its published comparison covers seven networks.

The default plotting command uses Matplotlib text rendering. To use the manuscript typography, pass `--usetex` on a system with LaTeX, `newtxtext`, `newtxmath`, and `dvipng` installed.

## Run training

```sh
python My_EGKD_main.py
python My_EGKD_main.py --all
python baseline_reproduction/run_baseline.py --method MLInfKD --dataset cora --smoke
```

The default EGKD run uses Cora at β/βth = 1.25 with seed 4332. The `--all` option trains the EGKD grid of eight networks, seven propagation conditions, and five seeds. Fresh GPU training can vary around Top-K boundaries. The assembled package's `README.md`, `config/paper_main.json`, and `baseline_reproduction/README.md` give the evaluation settings, hyperparameters, and baseline commands. Dataset sources and hashes are recorded in `data/SOURCES.md` and `data/manifest.json`.

## Limitations

EGKD was evaluated on graphs of up to 23,370 nodes. Training and structural feature costs at scales of 10⁵–10⁶ nodes remain to be studied. Influence is the expected final outbreak size of a single source under the assumed SIR dynamics. Rankings depend on that model and its parameters. The unweighted topologies of power and road networks omit flow, capacity, and load redistribution. Symmetrizing citation links omits direction and time. Domain-specific conclusions require corresponding propagation models and validation data.

See [LICENSE](./LICENSE) and [NOTICE.md](./NOTICE.md) for license scope and third-party material information.
