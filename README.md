# Emoji-Fused Sentiment Analysis: Paper Implementation with MLflow

**Assignment 2, MAI608/AIC530 Advanced Programming for AI (COMSATS, Dr. Muhammad Imran).** Student: FA26-RAI-043

This repository re-implements:

> A. Khan, D. Majumdar, B. Mondal, *"Sentiment analysis of emoji fused reviews using machine learning and BERT"*, **Scientific Reports 15:7538 (2025)**. [doi:10.1038/s41598-025-92286-0](https://doi.org/10.1038/s41598-025-92286-0) (PDF in [`paper/`](paper/))

It tracks every experiment with **MLflow**, including the Model Registry.

## What is implemented
| Paper component | Implementation |
|---|---|
| Twitter US Airline Sentiment dataset (14,640 tweets, 3 classes) | [`data/Tweets.csv`](data/Tweets.csv) |
| Variant I: emojis/emoticons removed, no augmentation | `preprocessing.handle_emojis(..., "I")` |
| Variant II: emojis → in-built dictionary tag words + SMOTE | `emoji.demojize` (CLDR names) + emoticon tags |
| Variant III: emojis → custom sentiment dictionary EMOJIXT + SMOTE | [`src/emoji_dictionary.py`](src/emoji_dictionary.py) (EMOJIXT-R, our re-creation; the original is not public) |
| Tokenisation, stop-words, lemmatisation, stemming, digit/punctuation removal | [`src/preprocessing.py`](src/preprocessing.py) (NLTK) |
| TF-IDF and Word2Vec (300-d) features; MNB, RF, SVM, LR | [`src/ml_utils.py`](src/ml_utils.py) |
| BERT-base fine-tuning (len 80, batch 16, lr 3e-5, Adam, 80:10:10) | [`src/bert_utils.py`](src/bert_utils.py) |
| Accuracy and per-class precision/recall/F1 | `ml_utils.compute_metrics` |

Everything is run and documented in **[`notebooks/Assignment2_Emoji_Sentiment_MLflow.ipynb`](notebooks/Assignment2_Emoji_Sentiment_MLflow.ipynb)**. The notebook is executed with all outputs, and its markdown cells hold the observations and the comparative analysis.

## MLflow
* Backend store: `mlflow.db` (SQLite, needed for the Model Registry). Artifacts: `mlruns/`.
* Experiment `Emoji-Sentiment-Airline-KhanEtAl2025`: 67 runs (48 ML grid + 16 leakage ablation + 3 BERT). Each run logs params, tags, metrics, a confusion matrix and the model.
* Model Registry: `airline-sentiment-ml` and `airline-sentiment-bert`, with aliases `champion` / `challenger`. The champion is loaded back with `models:/<name>@champion` and evaluated as a "testing environment".

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db      # http://127.0.0.1:5000
```
![MLflow runs](results/mlflow_screenshots/mlflow_experiment_runs.png)

*Note:* `mlflow.db`, `mlruns/` and `models/` (BERT checkpoints, ~440 MB each) are not pushed to GitHub because of their size. Running the notebook re-creates them.

## Reproduce
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook notebooks/Assignment2_Emoji_Sentiment_MLflow.ipynb
```
BERT runs for 10 epochs (as in the paper) if a CUDA GPU is available. On CPU it uses 2 epochs.

## Results (test-set accuracy; ML models use TF-IDF)
| Model | Variant I (paper / ours) | Variant II (paper / ours) | Variant III (paper / ours) | Ours, SMOTE **before** split (V-II / V-III) |
|---|---|---|---|---|
| SVM | 72 / **79.1** | 74 / **78.2** | 74 / **77.7** | 87.0 / 86.7 |
| LR | 73 / **79.5** | 75 / **78.8** | 75 / **78.8** | 84.2 / 84.3 |
| RF | 73 / **78.1** | 85 / **78.0** | 85 / **78.2** | 89.3 / 89.7 |
| MNB | 67 / **71.7** | 81 / **77.4** | 80 / **77.3** | 82.4 / 82.0 |
| BERT-base | 85 / **84.0** | 91 / **83.2** | 92 / **83.2** | n/a |

![paper vs ours](results/figures/paper_vs_ours.png)

**Key findings**
1. **BERT is the best model** (84.0%, macro-F1 0.79). Its Variant I result reproduces the paper within 1 point.
2. **Converting emojis to words helps on the tweets that contain emojis** (+3–5 points on that subset compared with deleting them). Because only ~6% of tweets contain emojis, the overall gain is only about 0.3–0.5 points.
3. **The paper's large Variant II/III gains (RF 85%, BERT 92%) are not reproduced when SMOTE is applied only to the training data.** If SMOTE is applied *before* the train/test split, our numbers jump to RF 89.7%, which reproduces and exceeds the paper's figures. The paper's per-class results are also consistent with a balanced, i.e. over-sampled, test set. We conclude that most of the reported gain comes from evaluation leakage.

Full tables: [`results/all_results.csv`](results/all_results.csv), [`results/comparison_with_paper.csv`](results/comparison_with_paper.csv). The detailed discussion is in notebook section 12.

## Documentation
[`docs/Study_and_Viva_Guide.md`](docs/Study_and_Viva_Guide.md) explains the whole project: the paper, every design decision, the results and likely viva questions.
