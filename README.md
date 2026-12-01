# The Signal Desk — Multi-Model Text Triage & Distribution-Shift Stress Test

**Live Demo (Streamlit Community Cloud):** https://tkomfcnqfddungikaq5c4k.streamlit.app/  
**Fine-Tuned Model (Hugging Face Hub):** https://huggingface.co/snehmehta1816/signal-desk-distilbert  

## Overview
**The Signal Desk** classifies incoming scientific abstracts into four research domains (**Computer Vision**, **Computational Linguistics**, **Econometrics**, and **Neurons & Cognition**) and evaluates how reliably classical, recurrent, and transformer models hold up under **temporal distribution shift** (training on 2021–2022 papers and stress-testing on 2025–2026 papers). It also implements a **confidence-based abstention gate ("I don't know")** to prevent overconfident errors on shifted inputs.

## Dataset Sources & Splits
All data was collected directly via the official **arXiv API** (`arxiv` Python package) using primary category tags (`cs.CV`, `cs.CL`, `econ.EM`, `q-bio.NC`), with zero personal identifiers (authors or emails) collected:
* **Main Dataset (`data/main_dataset.csv`):** 2,600 abstracts from **2021–2022** (650 per class), deduplicated and stratified 70% / 15% / 15% (`random_state=42`) into `train.csv` (1,820), `val.csv` (390), and `test.csv` (390).
* **Shifted Stress-Test Dataset (`data/shifted_clean.csv`):** 320 unseen abstracts from **2025–2026** (80 per class), verified to have zero overlap with the main dataset and used strictly for out-of-distribution evaluation.

## Model Comparison & Stress-Test Results

| Model | Original Test Macro-F1 (2021–2022) | Shifted Test Macro-F1 (2025–2026) | Performance Drop |
| :--- | :---: | :---: | :---: |
| **A. Classical Baseline** (`TF-IDF (1,2)-grams + LogisticRegression`) | 0.9718 | 0.9005 | -0.0713 |
| **B. Deep Recurrent** (`PyTorch Bidirectional LSTM + Mean/Max Pool`) | 0.9385 | 0.7794 | -0.1590 |
| **C. Fine-Tuned Transformer** (`distilbert-base-uncased`) | 0.9564 | **0.9006** | **-0.0557** |

### Stress-Test Analysis
The **PyTorch Bi-LSTM** suffered the steepest drop (`-0.1590` F1) because training word embeddings from scratch on ~1,820 abstracts overfits to 2021–2022 phrasing and maps novel 2025–2026 terminology to `<UNK>`. **TF-IDF + Logistic Regression** achieved the highest in-distribution score (`0.9718`) via exact surface keyword weights, but dropped `0.0713` points as newer research terminology emerged. **Fine-Tuned DistilBERT** was the most resilient under temporal shift (`0.9006` shifted Macro-F1, smallest drop of `-0.0557`), leveraging pre-trained self-attention and WordPiece subword tokenization to generalize across unseen terms.

## Bonus: Confidence Abstention ("I Don't Know") on Shifted Data
Applying a softmax confidence threshold $\tau$ on DistilBERT's predictions improves precision on the shifted 2025–2026 test set by abstaining on ambiguous or out-of-distribution inputs:

| Confidence Threshold ($\tau$) | Answered (%) | Macro Precision (Answered) | Macro F1 (Answered) |
| :--- | :---: | :---: | :---: |
| No Abstain ($\tau = 0.00$) | 100.0% | 0.9041 | 0.9006 |
| $\tau = 0.60$ | 97.8% | 0.9143 | 0.9111 |
| $\tau = 0.75$ | 95.6% | 0.9192 | 0.9157 |
| **$\tau = 0.85$ (Deployed)** | **92.2%** | **0.9309** | **0.9290** |
| $\tau = 0.90$ | 89.1% | 0.9385 | 0.9370 |

## Repository Structure
```text
the-signal-desk/
├── app/
│   ├── app.py                        # Streamlit web app with confidence abstention slider
│   └── requirements.txt              # Deployment dependencies (CPU PyTorch, Transformers, Streamlit)
├── data/
│   ├── main_dataset.csv              # Raw 2021–2022 arXiv abstracts (2,600 rows)
│   ├── shifted_dataset.csv           # Raw 2025–2026 arXiv abstracts (320 rows)
│   ├── train.csv / val.csv / test.csv # Stratified 70/15/15 splits
│   └── shifted_clean.csv             # Cleaned out-of-distribution test set
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb     # Dual-track cleaning, EDA plots, and stratified splits
│   ├── 02_classical_baseline.ipynb   # TF-IDF + Logistic Regression baseline
│   ├── 03_lstm_pytorch.ipynb         # PyTorch Bidirectional LSTM with mean/max pooling
│   └── 04_transformer_and_eval.ipynb # DistilBERT fine-tuning, 10 error analyses, and abstention bonus
├── scripts/
│   └── collect_data.py               # Reproducible arXiv API data collection script
└── README.md