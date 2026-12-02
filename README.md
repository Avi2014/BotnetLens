# BotnetLens 🔍

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Dataset: CTU-13](https://img.shields.io/badge/Dataset-CTU--13%20(19.97M%20flows)-orange.svg)](https://www.stratosphereips.org/datasets-ctu13)
[![Tests: 25 Passing](https://img.shields.io/badge/tests-25%20passed-brightgreen.svg)](ctu13-botnet-detection/tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**BotnetLens** is an end-to-end machine learning framework, cascade inference engine, and real-time network monitoring suite for detecting known and zero-day botnet traffic on NetFlow records. Built and benchmarked on all **19,976,700 flows** of the **CTU-13** dataset, it combines fast supervised family classification with benign-only unsupervised anomaly detection, an adaptive low-injection sensitivity mode, an interactive Streamlit dashboard, and a live Scapy packet sniffer.

---

## ✨ Key Highlights

- **Two-Phase Cascade Architecture**: Combines **Phase 1** supervised detection (binary Botnet/Benign + multi-class family attribution across 6 known botnet families) with **Phase 2** unsupervised anomaly detection trained strictly on benign traffic.
- **Zero-Day Proxy Evaluation**: Strictly isolates **NsisAy** (Scenario 12, 2,168 flows) from all Phase 1 training to evaluate unseen-family detection without data leakage.
- **Shortcut-Free Behavioral Modeling**: Extracts **16 Unified Behavioral Features (UBF)** from flow dynamics, rates, ratios, protocols, and TCP states—explicitly excluding IP addresses and port numbers from model inputs.
- **Adaptive Low-Injection Sensitivity Mode**: Automatically lowers the binary confidence threshold (`0.50 → 0.40`) and promotes borderline Phase 1 bot predictions when estimated bot traffic falls below `15%`, sustaining **91.2%–91.6% TPR** across a `10%–100%` *Neris* injection sweep.
- **Real-Time Throughput**: Achieves **0.033–0.044 ms/flow** batch cascade latency (~22,700–30,000 flows/sec on laptop hardware) with live Scapy 5-tuple flow capture, an ANSI terminal IDS monitor, and a 6-page Streamlit dashboard.

---

## 🏗 System Architecture & Cascade Logic

```text
Raw CTU-13 NetFlow (.binetflow) / Live PCAP / Scapy 5-Tuple Flows
                              │
                              ▼
       Phase 0: Schema Normalization, Cleaning & 16 UBF Features
                              │
                              ▼
         Phase 0: Scenario-Aware / Family-Holdout Splitting
           (Holdout: NsisAy excluded from all Phase 1 training)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   Phase 1: Supervised             Phase 2: Unsupervised
   (Binary + Multi-Class)          (Trained on Benign Only)
              └───────────────┬───────────────┘
                              ▼
                 Cascade Inference Engine
   ├── Binary = Botnet & Conf ≥ Threshold ──► KNOWN_BOTNET (+ Family ID)
   └── Benign or Conf < Threshold
           │
           ▼
   [Phase 2 Anomaly Detector]
     ├── Anomalous (or Soft-Botnet Boost) ──► NOVEL_BEHAVIOR (Zero-day alert)
     ├── Normal                           ──► BENIGN
     └── Model Unavailable                ──► UNCERTAIN
```

### Output Classification Categories

| Category | Meaning |
| :--- | :--- |
| `KNOWN_BOTNET` | Phase 1 detected botnet traffic at or above confidence threshold (`0.50` default; `0.40` in Low-Injection Sensitivity Mode) and assigned a family via the multi-class classifier. |
| `NOVEL_BEHAVIOR` | Routed to Phase 2 and flagged as anomalous (or promoted via Soft-Botnet Score Boost during low-injection sensitivity mode), surfacing unseen or zero-day threats. |
| `BENIGN` | Passed Phase 1 as benign/low-confidence and confirmed normal by Phase 2. |
| `UNCERTAIN` | Phase 1 was inconclusive and the Phase 2 anomaly detector was unavailable. |

---

## 📊 Dataset & Unified Behavioral Features (UBF)

### CTU-13 Dataset Breakdown

All **13 CTU-13 scenarios** (`19,976,700` total flows: `19,532,001` Benign and `444,699` Botnet) are processed with zero dropped rows after schema validation:

| Scenario(s) | Family | Clean Botnet Flows | Malware Profile | Pipeline Role |
| :--- | :--- | ---: | :--- | :--- |
| **1, 2, 9** | **Neris** | 246,889 | IRC botnet / spammer | Phase 1 Train/Test & Injection Sweep |
| **3, 4, 10, 11** | **Rbot** | 143,918 | IRC botnet / scanner | Phase 1 Train/Val/Test |
| **5, 13** | **Virut** | 40,904 | Polymorphic worm | Phase 1 Train/Test |
| **8** | **Murlo** | 6,127 | Spambot / reconnaissance | Phase 1 Test |
| **6** | **Menti** | 4,630 | HTTP botnet | Phase 1 Train |
| **7** | **Sogou** | 63 | Download bot | Phase 1 Train |
| **12** | **NsisAy** | 2,168 | Trojan / downloader | **Strict Holdout** (Zero-day proxy) |

**Family-Holdout Split (`reports/splits/split_manifest.json`)**:
- **Train**: `12,163,266` flows (Scenarios 2, 3, 4, 5, 6, 7, 9, 10, plus benign background from 12)
- **Validation**: `107,251` flows (Scenario 11)
- **Test**: `7,704,015` flows (Scenarios 1, 8, 13)
- **Holdout**: `2,168` flows (*NsisAy* botnet flows from Scenario 12)

### 16 Unified Behavioral Features (UBF)

Features are defined in [`ctu13-botnet-detection/config/feature_schema.json`](ctu13-botnet-detection/config/feature_schema.json) and extracted identically for offline CTU-13 records and live packet flows:

| Category | Features |
| :--- | :--- |
| **Volume & Timing (5)** | `duration`, `src_bytes`, `dst_bytes`, `total_bytes`, `total_packets` |
| **Rates & Ratios (3)** | `bytes_per_second`, `packets_per_second`, `bytes_ratio` (`src_bytes / total_bytes`) |
| **Packet Geometry (2)** | `mean_packet_size`, `src_mean_packet_size` |
| **Protocol One-Hot (3)** | `proto_tcp`, `proto_udp`, `proto_icmp` |
| **Connection State (3)** | `state_SF` (cleanly closed), `state_S0` (SYN without reply), `state_REJ` (rejected) |

---

## 📈 Verified Benchmark Results

All metrics below come directly from the completed pipeline artifacts under [`ctu13-botnet-detection/reports/`](ctu13-botnet-detection/reports/).

### Phase 1 — Binary Classification (Botnet vs. Benign)

Evaluated on the `7.70M`-flow test split (`reports/phase1/binary_results_all_algorithms.csv`):

| Algorithm | Accuracy | Balanced Acc | F1 | Macro F1 | ROC-AUC | PR-AUC | Train Time | Infer (ms/sample) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** ⭐ | **91.97%** | **90.84%** | **0.8954** | **0.9151** | **0.9788** | **0.9666** | 85.62 s | 0.0041 |
| **LightGBM** ⚡ | 91.07% | 89.94% | 0.8839 | 0.9057 | 0.9690 | 0.9550 | **3.46 s** | 0.0022 |
| **XGBoost** | 90.22% | 88.69% | 0.8698 | 0.8957 | 0.9696 | 0.9535 | 5.15 s | **0.0006** |
| **MLP** | 89.32% | 88.19% | 0.8618 | 0.8874 | 0.9482 | 0.9252 | 666.70 s | 0.0025 |
| **Logistic Regression** | 74.85% | 71.24% | 0.6272 | 0.7187 | 0.7171 | 0.6532 | 195.56 s | 0.0004 |
| **Linear SVM** | 61.75% | 53.25% | 0.1538 | 0.4533 | 0.4262 | 0.3815 | 14.36 s | 0.0003 |

> ⭐ **Random Forest** achieved the highest overall binary selection score (`0.9118`), while ⚡ **LightGBM** trained ~25× faster (`3.46 s`) with `91.07%` accuracy and `0.9690` ROC-AUC—making it the default binary model for real-time cascade experiments.

### Phase 1 — Multi-Class Family Attribution

Evaluated across `Benign` + 6 known botnet families (`Menti`, `Murlo`, `Neris`, `Rbot`, `Sogou`, `Virut`) (`reports/phase1/multiclass_results_all_algorithms.csv`):

| Algorithm | Accuracy | Balanced Acc | Weighted F1 | Macro F1 | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LightGBM** ⭐ | **71.96%** | **67.71%** | **0.7440** | **0.3583** | **17.60 s** |
| **MLP** | 61.05% | 54.80% | 0.5294 | 0.3471 | 486.25 s |
| **Random Forest** | 60.30% | 53.26% | 0.5881 | 0.2622 | 41.41 s |
| **XGBoost** | 57.83% | 50.28% | 0.5210 | 0.2685 | 24.99 s |
| **Linear SVM** | 45.26% | 34.91% | 0.3032 | 0.1819 | 4,036.41 s |
| **Logistic Regression** | 43.86% | 33.11% | 0.2693 | 0.1016 | 549.90 s |

### Phase 2 — Unsupervised Zero-Day Detection (Held-Out *NsisAy*)

Trained strictly on benign flows and evaluated on `32,000` benign, `87,091` known botnet, and `2,168` unseen *NsisAy* flows (`reports/phase2/anomaly_results_all_algorithms.csv`):

| Detector | Benign FPR | Known Botnet TPR | Holdout (*NsisAy*) TPR | ROC-AUC (Known) | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Local Outlier Factor (LOF)** | 5.00% | 6.16% | **35.89%** | 0.5919 | 7.70 s |
| **Isolation Forest** | **3.93%** | 9.25% | 14.81% | 0.5901 | **1.27 s** |
| **One-Class SVM** | 14.44% | **11.53%** | 9.96% | 0.4458 | 8.62 s |
| **Elliptic Envelope** | 4.94% | 8.64% | 9.36% | **0.6032** | 4.13 s |

### Graded *Neris* Injection Sweep (`0% → 100%`)

Using **LightGBM + Isolation Forest** with Low-Injection Sensitivity Mode across 11 traffic mixes (`10,000` flows per run, `reports/injection/injection_sweep_results.csv`):

| Injection % | Neris Flows | Benign Flows | Detection TPR | Benign FPR | `KNOWN_BOTNET` | `NOVEL_BEHAVIOR` | `BENIGN` | Latency (ms/flow) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0%** | 0 | 10,000 | — | 9.38% | 502 | 436 | 9,062 | 0.076 |
| **10%** | 1,000 | 9,000 | **91.20%** | 9.29% | 1,339 | 409 | 8,252 | 0.035 |
| **20%** | 2,000 | 8,000 | **91.50%** | 9.31% | 2,200 | 375 | 7,425 | 0.035 |
| **30%** | 3,000 | 7,000 | **91.47%** | 9.33% | 3,062 | 335 | 6,603 | 0.033 |
| **50%** | 5,000 | 5,000 | **91.50%** | 9.16% | 4,769 | 264 | 4,967 | 0.035 |
| **70%** | 7,000 | 3,000 | **91.63%** | 9.50% | 6,487 | 212 | 3,301 | 0.037 |
| **90%** | 9,000 | 1,000 | **91.62%** | 8.40% | 8,191 | 139 | 1,670 | 0.044 |
| **100%** | 10,000 | 0 | **91.40%** | 0.00% | 9,027 | 113 | 860 | 0.042 |

---

## ⚡ Quick Start

### 1. Environment Setup

```bash
git clone <your-repo-url>
cd BotnetLens/ctu13-botnet-detection

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
python scripts/validate_environment.py
```

Optional packages for the web dashboard, live packet capture, and hardware SSH orchestration:

```bash
pip install streamlit scapy paramiko
```

### 2. Verify with Automated Tests (No Raw Dataset Needed)

All 25 unit and integration tests run on lightweight synthetic fixtures:

```bash
pytest -v
```

### 3. Run Cascade Inference on Sample Flows

```bash
# Single flow JSON
python src/cascade_inference.py --input examples/sample_flow.json

# Batch CSV
python src/cascade_inference.py --input examples/sample_batch.csv --output predictions.csv
```

> **Note**: Running inference requires trained `.joblib` weights in `models/`. See [Handling Datasets & Pre-trained Models](#-handling-datasets--pre-trained-models) below.

---

## 🖥️ Interactive Dashboard, Real-Time Sniffer & Testbed

### Streamlit Analytics & Injection Dashboard (`src/dashboard.py`)

Launch the 6-page interactive UI (*Overview*, *Hardware Setup*, *Injection Demo*, *Model Results*, *Charts*, *Full Report*):

```bash
streamlit run src/dashboard.py
```

### Graded Injection Sweep & Live Demo Streaming

```bash
# Run the 11-level (0% -> 100%) Neris injection benchmark
python src/inject_experiment.py --binary-model lightgbm --anomaly-model isolation_forest

# Stream real CTU-13 Neris + Benign flows into reports/live/live_detections.csv
python src/demo_inject.py --stream --injection 60 --duration 300
```

### Live Packet Sniffer & Terminal IDS Monitor

On Windows, install [Npcap](https://npcap.com/) (on Linux, `libpcap` is standard):

```bash
# List available capture interfaces
python src/realtime_sniffer.py --list-ifaces

# Capture live traffic (or pass --pcap capture.pcap for offline PCAP replay)
python src/realtime_sniffer.py --iface "Ethernet" --duration 60

# In a separate terminal, watch real-time detections and rolling alert rates
python src/hardware_monitor.py
```

### Isolated Lab C&C Hardware Testbed (Optional)

> ⚠️ **For isolated academic lab networks only** — never run on public or production networks.

```bash
# On Raspberry Pi 4 (Simulated Neris IRC C&C server + bot agents on TCP/6667):
python3 src/cc_server.py --port 6667 --ping-interval 30
python3 src/bot_agent.py --cc-host 192.168.1.2 --injection 30

# On Monitor PC connected to a port-mirrored managed switch:
python src/hardware_experiment.py --rpi-ip 192.168.1.2 --iface Ethernet --duration 60
```

---

## 🔄 Full Pipeline Reproduction

### Fast Dev Mode (< 3 minutes)

```bash
python src/run_full_pipeline.py --strategy family_holdout --max-rows 50000
```

### Complete End-to-End Pipeline or Modular Execution

```bash
# Full end-to-end run on all 19.97M flows
python src/run_full_pipeline.py --strategy family_holdout

# Or execute individual phases modularly:
python src/extract_ctu13.py
python src/clean_ctu13.py
python src/family_feature_analysis.py
python src/split_data.py --strategy family_holdout --holdout-family NsisAy
python src/train_phase1_binary.py
python src/train_phase1_multiclass.py
python src/train_phase2_anomaly.py
python src/generate_visualizations.py
```

---

## 💾 Handling Datasets & Pre-trained Models

To keep cloning fast and stay within GitHub's 100 MB file limit:

- **Raw & Split Datasets (`ctu13-botnet-detection/data/`)**: Excluded via `.gitignore`. Download CTU-13 from the [Stratosphere IPS CTU-13 Repository](https://www.stratosphereips.org/datasets-ctu13) and extract scenario folders `1/`–`13/` into `ctu13-botnet-detection/data/raw/CTU-13-Dataset.tar/`.
- **Trained Model Weights (`*.joblib`)**: Excluded via `.gitignore`. Reproduce all checkpoints locally via `run_full_pipeline.py` (or `--max-rows 50000` for fast local training), or attach pre-trained weights via GitHub Releases.
- **Tracked Results & Fixtures**: Evaluation CSV summaries under `reports/` (`binary_results_all_algorithms.csv`, `multiclass_results_all_algorithms.csv`, `anomaly_results_all_algorithms.csv`, `injection_sweep_results.csv`, etc.), sample inputs in `examples/`, and synthetic test fixtures in `tests/` are included in the repository.

---

## 📂 Repository Structure

```text
BotnetLens/
├── ctu13-botnet-detection/
│   ├── config/
│   │   ├── default.yaml                  # Pipeline hyperparameters & splitting config
│   │   └── feature_schema.json           # 16 UBF feature definitions
│   ├── data/                             # raw / interim / processed / splits (git-ignored)
│   ├── examples/                         # sample_flow.json & sample_batch.csv
│   ├── models/                           # phase1/, phase2/, metadata/ (.joblib git-ignored)
│   ├── reports/                          # Evaluation CSVs, charts, logs & injection results
│   ├── scripts/
│   │   └── validate_environment.py       # Dependency & version verification
│   ├── src/
│   │   ├── extract_ctu13.py              # Phase 0: raw .binetflow ingestion
│   │   ├── clean_ctu13.py                # Phase 0: schema & label sanitization
│   │   ├── ubf_features.py               # Phase 0: 16 UBF schema extraction
│   │   ├── feature_engineering.py        # Phase 0: rate/ratio/state computation
│   │   ├── family_feature_analysis.py    # Phase 0: per-family distinctiveness & Kruskal-Wallis
│   │   ├── split_data.py                 # Phase 0: family_holdout / scenario_aware / random
│   │   ├── preprocessing.py              # Scaler/imputer/encoder pipeline
│   │   ├── train_phase1_binary.py        # Phase 1: 6-model binary benchmark
│   │   ├── train_phase1_multiclass.py    # Phase 1: 6-model family classification benchmark
│   │   ├── train_phase2_anomaly.py       # Phase 2: 4-model benign-only anomaly benchmark
│   │   ├── cascade_inference.py          # Two-phase cascade + Low-Injection Sensitivity Mode
│   │   ├── inject_experiment.py          # 0%–100% graded Neris injection sweep
│   │   ├── dashboard.py                  # 6-page Streamlit interactive dashboard
│   │   ├── realtime_sniffer.py           # Live Scapy 5-tuple flow sniffer & PCAP analyzer
│   │   ├── hardware_monitor.py           # ANSI live terminal IDS monitor
│   │   ├── demo_inject.py                # Live demo stream injector
│   │   ├── cc_server.py                  # Isolated lab IRC C&C simulator
│   │   ├── bot_agent.py                  # Isolated lab Neris-profile bot agent
│   │   ├── hardware_experiment.py        # SSH + port-mirror hardware sweep controller
│   │   ├── generate_visualizations.py    # Comparative Phase 1/2 figures
│   │   └── run_full_pipeline.py          # End-to-end pipeline orchestrator
│   ├── tests/                            # 25 pytest unit & integration tests
│   ├── QUICK_START.md                    # Concise PowerShell setup walkthrough
│   ├── README.md                         # Subproject technical reference
│   └── requirements.txt                  # Core Python dependencies
├── .gitignore                            # Global git exclusions
├── LICENSE                               # MIT License
└── README.md                             # Project overview (this file)
```

---

## ⚠️ Ethical Use & Limitations

1. **Benchmark Vintage**: CTU-13 was captured in 2011 on x86 hosts; while ideal for behavioral flow modeling and reproducible cascade benchmarking, it is not a standalone defense against modern encrypted or IoT botnets (e.g., Mirai).
2. **Zero-Day Proxy**: Evaluating on held-out *NsisAy* demonstrates generalization to an unseen CTU-13 family (`35.89%` holdout TPR with LOF at `5.00%` benign FPR), though real-world zero-day malware may employ active evasion.
3. **Authorized Research Only**: The C&C simulator (`cc_server.py`), bot agent (`bot_agent.py`), and packet sniffer (`realtime_sniffer.py`) are strictly intended for isolated lab testbeds and academic defensive research.

---

## 📚 Further Documentation & License

- Detailed technical guide: [`ctu13-botnet-detection/README.md`](ctu13-botnet-detection/README.md)
- PowerShell quick start: [`ctu13-botnet-detection/QUICK_START.md`](ctu13-botnet-detection/QUICK_START.md)
- License: [MIT License](LICENSE)
