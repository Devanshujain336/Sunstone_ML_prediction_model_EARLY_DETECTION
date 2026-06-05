# 🌟 Sunstone: IoT Heart Rate Abnormality Detection & Alert Engine

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green.svg?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.ai/)
[![Signal Processing](https://img.shields.io/badge/SciPy-Signal-lightgrey.svg?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org/)

Sunstone is a smart, edge-compatible machine learning pipeline designed to predict, monitor, and flag heart rate abnormalities in real-time. Built specifically to power the **Sunstone Wearable Band** and **Sunstone Pendant**, the engine processes raw Electrocardiogram (ECG) and derived Heart Rate (HR) sequences to deliver early detections of cardiac anomalies.

Whenever an abnormality is identified, the system triggers alerts through **variable communication channels** (Mobile app notifications, SMS, cloud dashboards, or emergency contact relays) to enable rapid clinical intervention.

---

## 🧭 System Overview

The engine utilizes a hybrid machine learning strategy. A custom dual-branch neural network (`CustomHybridNet`) processes high-resolution raw ECG signals and low-frequency heart rate telemetry in parallel. This deep neural framework acts as an embedding extractor, feeding a downstream tree-boosted `XGBClassifier` to maximize diagnostic accuracy.

```mermaid
graph TD
    %% Define Styles
    classDef default fill:#1a1c23,stroke:#5865f2,stroke-width:1px,color:#fff;
    classDef input fill:#222,stroke:#00b0ff,stroke-width:2px,color:#fff;
    classDef branch fill:#2c3e50,stroke:#e91e63,stroke-width:2px,color:#fff;
    classDef fuse fill:#1e272c,stroke:#9c27b0,stroke-width:2px,color:#fff;
    classDef classifier fill:#2d3748,stroke:#4caf50,stroke-width:2px,color:#fff;
    classDef loss fill:#3c1e1e,stroke:#f44336,stroke-width:1px,color:#fff;

    %% Nodes
    raw["Raw ECG Segment (10,800 pts, 360 Hz)"]:::input
    hr_seq["Derived HR Sequence (30 pts)"]:::input

    subgraph Signal Processing [Signal Preprocessing Pipeline]
        raw -->|"Bandpass Filter (0.5–40 Hz)"| filtered["Filtered ECG"]
        filtered -->|"R-Peak Detection (SciPy)"| peaks["R-peaks"]
        peaks -->|"R-R Intervals & BPM Projection"| hr_seq
    end

    subgraph DeepLearning [Stage 1: CustomHybridNet Embedding Extractor]
        filtered --> LB["LocalBranch (CNN + SE-ResBlocks)"]:::branch
        hr_seq --> TB["TemporalBranch (BiLSTM + 1D Conv)"]:::branch
        
        LB -->|"Local Embedding (64-dim)"| l_feat
        TB -->|"Temporal Embedding (64-dim)"| t_feat
        
        l_feat & t_feat -->|"L2 Normalize & Concatenate"| Fusion["ConcatFusion Layer"]:::fuse
        Fusion -->|"Joint Projection (FC + Dropout)"| joint_emb["Joint Representation (256-dim)"]:::fuse
    end

    subgraph Boosting [Stage 2: XGBoost Classifier]
        joint_emb -->|"Feature Vectors"| XGB["XGBoost Classifier"]:::classifier
        XGB -->|"Early Alert System"| Output["Diagnostic: Normal / Abnormal (Alert)"]:::classifier
    end

    subgraph Supervision [Multi-Head Deep Supervision & Training Loss]
        joint_emb -->|"Surrogate Output"| main_loss["Surrogate Binary Cross-Entropy Loss"]:::loss
        l_feat -->|"Aux Local Output"| aux_l_loss["Aux Local Loss (0.4x Weight)"]:::loss
        t_feat -->|"Aux Temp Output"| aux_t_loss["Aux Temporal Loss (0.4x Weight)"]:::loss
        l_feat & t_feat -->|"Balance Regularization"| bal_loss["Branch Balance Loss (0.1x Weight)"]:::loss
    end
```

---

## 🛠️ Data Engineering & Signal Pipeline

The pipeline transforms raw signal streams into clean segments suitable for machine learning models. 

1. **Database Integration**: Runs on the **MIT-BIH Arrhythmia Database (mitdb)** registry. It splits annotations into normal beats (`N`) and abnormal categories (`L, R, V, F, J, A, S, E, j, e, n, /, f, Q, !, [, ], a, x, r`).
2. **Window Segmentation**: Divides records into 30-second sliding windows (`SEGMENT_SEC = 30`) at a sampling frequency of 360 Hz (`FS = 360`), yielding `10,800` data points per raw segment.
3. **Bandpass Filtering**: A 4th-order butterworth bandpass filter ([0.5 Hz, 40.0 Hz]) removes high-frequency noise and baseline wander.
4. **R-Peak Extraction**: Detects ventricular contractions (R-peaks) dynamically using `scipy.signal.find_peaks` with a minimum distance threshold of `0.2 * FS` and height constraints set at the 70th percentile of the signal.
5. **Heart Rate Derivation**: Converts the intervals between consecutive R-peaks into localized heart rates (BPM) across 30 distinct sub-windows to form a 30-point sequence.
6. **Majority Labeling**: The window label is determined by a majority vote: if $\ge 50\%$ of annotations in a window are abnormal, the entire window is labeled **Abnormal (1)**, otherwise it is **Normal (0)**.

---

## 🧬 Neural Network Architecture

The code defines a deep learning feature extractor with custom modules:

### 1. [LocalBranch](file:///c:/Users/devan/OneDrive/Desktop/CODING/Sunstone-ML%20prediction_research/heart_Bnormality_prediction/Architechture.ipynb#L232)
Processes high-frequency raw ECG points using a fast 1D convolutional residual path:
- **Stem Convolution**: Downsamples the input via a stride-4 convolution layer (kernel size 7), mapping $1 \to 32$ channels.
- **Squeeze-and-Excitation Residual Blocks ([SEResBlock](file:///c:/Users/devan/OneDrive/Desktop/CODING/Sunstone-ML%20prediction_research/heart_Bnormality_prediction/Architechture.ipynb#L196))**: Two residual blocks execute local feature extraction with channel attention.
  - Channel attention is applied by a [SqueezeExcitation](file:///c:/Users/devan/OneDrive/Desktop/CODING/Sunstone-ML%20prediction_research/heart_Bnormality_prediction/Architechture.ipynb#L182) module that average-pools signals, squeezes them to $1/16$ channel size, applies a ReLU, recovers the dimensionality, and scales the block output via a Sigmoid activation.
- **Pooling**: Global Max Pooling aggregates representations to a $64$-dimensional vector.

### 2. [TemporalBranch](file:///c:/Users/devan/OneDrive/Desktop/CODING/Sunstone-ML%20prediction_research/heart_Bnormality_prediction/Architechture.ipynb#L217)
Extracts heart rate trend features from low-frequency 30-point HR sequences:
- **BiLSTM Layer**: Processes sequence inputs bidirectionally with a hidden dimension of 64 ($2 \times 64 = 128$ dimensions total).
- **1D Convolution & Pooling**: Adapts LSTM dimensions to $64$ channels using a kernel-5 convolution layer, followed by Global Max Pooling to extract a $64$-dimensional vector.

### 3. [ConcatFusion & Multi-Task Loss](file:///c:/Users/devan/OneDrive/Desktop/CODING/Sunstone-ML%20prediction_research/heart_Bnormality_prediction/Architechture.ipynb#L253)
Merges feature vectors securely while maintaining a balanced contribution from both branches:
- **L2 Normalization**: Branch outputs are normalized before concatenation to avoid gradient scaling issues.
- **Branch Balance Regularizer**:
  $$\mathcal{L}_{\text{balance}} = \frac{|\lVert h_{\text{temporal}} \rVert - \lVert h_{\text{local}} \rVert|}{\lVert h_{\text{temporal}} \rVert + \lVert h_{\text{local}} \rVert + \epsilon}$$
  This regularizer prevents the network from ignoring one signal modality and relying entirely on the other.
- **Deep Supervision**: Auxiliary heads supervise the branches individually during training:
  $$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{main}} + 0.4 \cdot \mathcal{L}_{\text{temporal\_aux}} + 0.4 \cdot \mathcal{L}_{\text{local\_aux}} + 0.1 \cdot \mathcal{L}_{\text{balance}}$$

---

## ⚡ Stage 2: Tree-Boosted Classifier

Directly applying linear heads to embeddings can overlook complex high-order feature crossings. Stage 2 solves this:
1. Extracts trained **256-dimensional joint embeddings** from the projection block.
2. Trains an `XGBClassifier` with scale adjustments for class imbalance:
   - **Estimators**: 500
   - **Learning Rate**: 0.02
   - **Max Depth**: 4
   - **Positional Scale Weight**: 2.0 (forces sensitivity towards abnormal events)
3. Evaluates predictions on metrics like F1-Score, Recall, Precision, and ROC-AUC.

---

## 📡 Sunstone Wearable Integration & Alerts

The design fits the strict compute, memory, and energy envelopes of wearable hardware:

| Form Factor | Primary Signal | Local Telemetry | Notification Routing |
| :--- | :--- | :--- | :--- |
| **Wearable Band** | Continuous photoplethysmography (PPG) / micro-ECG dry electrodes. | Raw signal buffering and on-wrist step/noise filtering. | Syncs with companion app via BLE, triggering SMS or cloud alerts. |
| **Pendant** | Continuous chest-contact micro-ECG sensor. | Higher fidelity raw trace storage and immediate motion-artifact removal. | Direct LTE/Wi-Fi or cellular-tethered relay for critical alarms. |

> [!IMPORTANT]
> **Variable Warning Channels**: Detections of abnormalities (e.g. sustained tachyarrhythmias, ventricular runs, bradycardia) route notifications immediately through three tiers:
> 1. **Immediate Tier**: Push notifications on the companion mobile app + localized wrist vibration.
> 2. **Emergency Tier**: Automated cellular SMS sent to pre-configured family contacts with recent coordinates.
> 3. **Clinical Tier**: Secure webhook alerts sent to healthcare dashboards for clinical review.

---

## 🚀 Execution & Usage

### Prerequisites
Install dependencies via pip:
```bash
pip install torch numpy scipy scikit-learn xgboost wfdb tqdm
```

### Running the Pipeline
You can run the full pipeline, from database fetching and segment generation to Stage 1 Deep Learning and Stage 2 XGBoost classification:

1. Open the [Architechture.ipynb](file:///c:/Users/devan/OneDrive/Desktop/CODING/Sunstone-ML%20prediction_research/heart_Bnormality_prediction/Architechture.ipynb) notebook.
2. Run the cells in order. The pipeline automatically pulls and registers the necessary files from the **PhysioNet MIT-BIH Arrhythmia Database** (`mitdb`).
3. An audit report outputs the branch utilization norm ratio to verify that both branches contribute to the predictions:
   ```text
   🔍 Branch Utilisation Audit (train embeddings):
        Temporal (HR) branch  ‖h‖ = 0.9854
        Local (ECG) branch    ‖h‖ = 0.8123
   Both branches are active (norm ratio 1.21×). Fusion is healthy.
   ```
4. The final Stage 2 classification report lists the model performance (Accuracy, Precision, Recall, F1-Score, and ROC-AUC) on validation subsets.
