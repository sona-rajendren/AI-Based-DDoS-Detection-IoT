# AI-Based DDoS Detection for IoT

**🚀 Live Demo:** [AI-Based DDoS Detection Dashboard](https://sona-ai-ddos-detection.streamlit.app)

This project explores binary DDoS detection on Edge-IIoTset traffic and compares centralized baseline classifiers with a federated learning (FedAvg) model. It includes feature extraction, dataset summaries, a local federated simulation, and a Flower client/server implementation.

## What the project does

- Selects Normal traffic and four DDoS categories: TCP, UDP, ICMP, and HTTP.
- Extracts ten packet-level features from the dataset and applies fixed scaling so each client uses the same feature representation.
- Trains Decision Tree and Gaussian Naive Bayes centralized baselines.
- Simulates federated averaging with a small neural network by default (`FL_MODEL=mlp`); `FL_MODEL=logreg` selects a linear classifier.
- Reports binary classification metrics: Normal is label `0`; any selected DDoS type is label `1`.

This is a project prototype. The selected features do not include flow-rate, duration, or source-diversity statistics, and the results should not be treated as evidence of production detection performance.

## Requirements

- Python 3.10 or newer is recommended.
- The Edge-IIoTset CSV for real-data results. The default expected path is `dataset/raw/DNN-EdgeIIoT-dataset.csv`.

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the dataset CSV at the default path, or set `DATASET_PATH` to its location. Keep downloaded files under `dataset/raw/`; raw and processed dataset files are ignored by Git. The CSV needs an `Attack_type` column and the protocol columns used by `src/features.py`. When the configured dataset file is missing, the loader warns and generates a small synthetic dataset for demonstration; synthetic results are not real Edge-IIoTset results.

## Run the workflows

Run these commands from the repository root:

```bash
# Dataset summary and plots in reports/
python -m src.eda

# Centralized Decision Tree and Naive Bayes baselines
python -m src.train_baselines

# In-process FedAvg simulation (does not require a Flower server)
python -m src.fl.simulate --clients 3 --rounds 10
```

The centralized models are saved under `models/`. The simulation saves the global model and convergence history/plot under `models/` and `reports/`.

### Flower client/server mode

Start the server in one terminal:

```bash
python -m src.fl.server --rounds 5 --min-clients 3
```

Start one client process per participating node (in separate terminals or machines):

```bash
python -m src.fl.client --cid 0 --num-clients 3 --server 127.0.0.1:8080
python -m src.fl.client --cid 1 --num-clients 3 --server 127.0.0.1:8080
python -m src.fl.client --cid 2 --num-clients 3 --server 127.0.0.1:8080
```

For a label-skewed client partition, add `--non-iid` to each client command. This implementation's non-IID option only skews the binary labels; it does not simulate device, time, or attack-type-specific distributions. The Flower server binds to `0.0.0.0:8080` by default, so use an appropriate reachable address and network controls when running across machines. The clients currently load the same dataset and use its common test split for evaluation, which is a simulation convenience rather than a privacy-preserving deployment design.

### ESP32 and live network monitoring

This project uses no physical sensors. The ESP32 sends MQTT heartbeat traffic; optional live AI scoring passively captures network packets on a Linux host using `src/live/packet_monitor.py`. For the ESP32 setup, packet visibility requirements, and live scoring instructions, see [HARDWARE_GUIDE.md](HARDWARE_GUIDE.md). Live capture needs a trusted model bundle and Linux packet-capture privileges.

## Configuration

The defaults are in `src/config.py`; these can be overridden with environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `DATASET_PATH` | `dataset/DNN-EdgeIIoT-dataset.csv` | Dataset CSV path |
| `FL_SERVER_ADDRESS` | `127.0.0.1:8080` | Client's server address |
| `FL_NUM_ROUNDS` | `5` | Federated rounds |
| `FL_NUM_CLIENTS` | `3` | Expected client count |
| `FL_LOCAL_EPOCHS` | `3` | Local training epochs per round |
| `FL_MODEL` | `mlp` | Federated model: `mlp` or `logreg` |

`src.data_pipeline.load_dataset()` defaults to a 100,000-row balanced sample when enough rows are available. Sampling is capped by the available count for each selected class. The train/test split is stratified by the five original traffic types, while model predictions and headline metrics combine all four DDoS types into the binary attack class.

## Outputs

- `reports/dataset_summary.md`: sampled class counts and feature list.
- `reports/class_distribution.png`, `reports/feature_means_by_class.png`: dataset plots.
- `reports/fl_history*.json`, `reports/fl_convergence*.png`: simulation history and plots.
- `models/decision_tree.pkl`, `models/naive_bayes.pkl`, `models/global_model.pkl`: serialized model bundles with metadata and, where available, evaluation metrics.

Model files use `joblib`. Only load model bundles from sources you trust.

## Metrics and interpretation

The evaluation reports accuracy, precision, recall, F1, ROC AUC, a 2x2 confusion matrix, false-positive rate, and detection by original traffic type. The binary class balance in the sampled dataset is approximately 50% Normal and 50% attacks when all target classes have enough rows. Metrics from that balanced sample may not reflect real-world traffic prevalence, where false-positive rates and precision can differ substantially.

The included dataset summary describes one run and should be regenerated after changing the data, sampling settings, or feature pipeline. The synthetic fallback is useful for checking that the workflow runs, but should not be used to claim performance on real network traffic.

