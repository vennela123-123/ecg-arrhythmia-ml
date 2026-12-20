# ECG Arrhythmia Detection with ML and LLM Reports

Detects **Normal**, **Atrial Fibrillation (AFib)** and **First-degree AV Block (AVB1)** from an ECG.
It started as a hardware project (AD8232 + Arduino Nano 33 BLE Sense with TinyML) and grew into
a full ML pipeline with a REST API and LLM-written reports.

**Stack:** Python · NeuroKit2 · scikit-learn · PyTorch · FastAPI · Docker · Claude / OpenAI API · Edge Impulse

> Demo video: _add link_ · Hardware photos: [hardware/](hardware/)

## How it works

```
ECG signal (device or PTB-XL dataset)
   │
   ▼
Signal processing (code)       filter → find R peaks → find P waves
   │
   ▼
Features                       RR variability, PR interval, P-wave ratio, heart rate
   │
   ├──► Rule-based baseline    clinical rules (PR > 200 ms, irregular RR)
   ├──► Random Forest          learns from the features
   └──► 1D-CNN                 learns straight from the raw waveform
   │
   ▼
LLM report                     explains the result in simple English + fixed safety note
   │
   ▼
FastAPI  POST /predict
```

**Three paradigms:** deterministic code (signal processing + rules), predictive ML
(Random Forest, 1D-CNN), and an LLM for the report.

**Guardrails in the report:** the LLM never makes the prediction. It only explains numbers it
is given, and code always adds a "not a medical diagnosis" line. Without an API key, a
template report is used, so the app never breaks.

## Results (PTB-XL test fold 10)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Rule-based baseline | _fill in_ | _fill in_ |
| Random Forest (features) | _fill in_ | _fill in_ |
| 1D-CNN (raw signal) | _fill in_ | _fill in_ |
| Edge Impulse on Arduino (hardware) | _fill in_ | – |

Add the confusion matrix and the top features from `models/metrics.json` here.

## What broke (and how I fixed it)

Write your real stories here as you build. Things to watch for:
- Records with noisy or flat signals where no P wave is found → features become empty (NaN).
- NORMAL has ~9,000 records but AFib and AVB1 far fewer → the model ignores the small classes
  unless you balance them.
- PR interval measurement at 100 Hz vs 500 Hz.

## Run it

```bash
pip install -r requirements.txt
pytest -q                              # 10 tests, no dataset needed
```

**1. Get the data.** Download PTB-XL (about 1.7 GB) from
https://physionet.org/content/ptb-xl/1.0.3/ and unzip it so this file exists:
`data/ptb-xl/ptbxl_database.csv`

**2. Train.**
```bash
python -m src.data      # class counts + feature table (a few minutes the first time)
python -m src.train     # rule baseline vs Random Forest -> models/metrics.json
```

**3. Optional: 1D-CNN.**
```bash
pip install -r requirements-cnn.txt --index-url https://download.pytorch.org/whl/cpu
python -m src.cnn
```

**4. Run the API.**
```bash
uvicorn app.main:app --reload          # open http://localhost:8000/docs
```
Or with Docker, after training: `docker build -t ecg-api . && docker run -p 8000:8000 ecg-api`

## Project structure

```
src/
  data.py       load PTB-XL, keep NORMAL / AFIB / AVB1, build the feature table
  features.py   RR and PR interval features + rule-based baseline
  train.py      Random Forest vs rules, saves model and metrics
  cnn.py        1D-CNN on the raw signal (PyTorch)
  report.py     LLM report with guardrails
app/main.py     FastAPI /predict endpoint
hardware/       Arduino code, MATLAB scripts, Edge Impulse results
tests/          10 tests using simulated ECG signals
```

## Build plan

| Week | Goal |
|---|---|
| 1 | Upload hardware files, run tests, download PTB-XL, run `src.data` |
| 2 | Train, fill the Results table, write "What broke" |
| 3 | 1D-CNN, compare with Random Forest |
| 4 | Docker + deploy the API (Render or AWS), add the live link |

**Dataset:** Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*,
Scientific Data, 2020. Licence: CC BY 4.0.
