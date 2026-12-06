# Assignment 2: Study and Viva Guide

**Course:** MAI608/AIC530 Advanced Programming for AI (Dr. Muhammad Imran)
**Paper:** Khan, Majumdar & Mondal, *"Sentiment analysis of emoji fused reviews using machine learning and BERT"*, Scientific Reports 15:7538 (2025)

This guide explains what the assignment asks, what the paper does, what I built and why, what the results are, and how to answer viva questions. Read it once from start to end. Before the viva, re-read sections 7, 10 and 11.

---

## 1. What the assignment asks (10 marks)

| Part | Marks | What is required | Where it is in my work |
|---|---|---|---|
| Paper implementation | 4 | Follow the paper's method: preprocess, train, evaluate with its metrics (accuracy, precision, recall, F1) | Notebook sections 2 to 8, `src/` |
| Experiment tracking | 3 | Log parameters, metrics and trained models with MLflow so configurations and ablations can be compared. Register the best model in the MLflow Model Registry for later testing or deployment | Notebook sections 6, 7, 9, 10 |
| Comparative analysis | 3 | Compare your results with the paper's results and discuss the differences in Jupyter markdown | Notebook sections 11–12 |

**What you submit:** a GitHub repository link (the paper + your implementation) and **one screenshot of the MLflow UI** posted on MS Teams. A short viva follows in the lab.

---

## 2. The paper in plain words

**Problem.** Companies such as airlines read customer tweets to see whether people are happy (sentiment analysis). Tweets contain emojis (😡 👍 ❤️) and emoticons (`:)` `:(`). Most researchers **delete** them during data cleaning. The authors say this throws away useful sentiment information. A tweet like "my flight 😡" is clearly negative only because of the emoji.

**Their idea.** Don't delete emojis. **Convert them into words** so that ordinary text models can use them. They test three versions ("variants"):

| Variant | What happens to emojis | Class balancing |
|---|---|---|
| I | Deleted (the usual practice) | None |
| II | Replaced by the emoji's **official name** from a built-in dictionary: ❤️ becomes `red_heart`, 👍 becomes `thumbs_up` | SMOTE |
| III | Replaced by **sentiment words** from their own dictionary **EMOJIXT** (250 emojis): ❤️ becomes *love*, 😊 becomes *happiness*, 👍 becomes *like* | SMOTE |

**Dataset.** Twitter US Airline Sentiment (Kaggle). It has 14,640 tweets to 6 US airlines, each labelled negative, neutral or positive.

**Models.**
* Classical ML: Multinomial Naive Bayes (MNB), Random Forest (RF), SVM and Logistic Regression (LR), each on TF-IDF features and on Word2Vec (300-d) features.
* Deep learning: BERT-base fine-tuned for 3-class classification (max length 80, batch 16, 10 epochs, learning rate 3e-5, Adam).
* Splits: 80:20 for ML; 80:10:10 (train/validation/test) for BERT.

**Their claimed results (Table 2).** RF reaches 73% in Variant I and **85%** in Variants II/III. BERT reaches 85% in Variant I, 91% in Variant II and **92%** in Variant III. They claim to beat earlier work by 9%.

---

## 3. Background concepts you must know

### 3.1 Sentiment analysis
Text classification where the classes are feelings (negative, neutral, positive). Here it is **multi-class** (3 classes), not binary.

### 3.2 Preprocessing steps (paper section "Basic text processing")
* **Tokenisation:** split text into tokens. "I love it" becomes ["I", "love", "it"]. I used the NLTK tokenizer for ML and the BERT WordPiece tokenizer for BERT.
* **Stop-word removal:** drop very common words with little meaning (the, a, to, is). I used the NLTK list **but kept negations** (not, no, never), because "not good" and "good" have opposite sentiment.
* **Lemmatisation:** reduce a word to its dictionary form using vocabulary knowledge (better becomes good, flights becomes flight). I used WordNet.
* **Stemming:** chop suffixes by rule, without understanding (calling, called and calls all become *call*; flying becomes *fli*). I used the Porter stemmer. The paper applies both lemmatisation and stemming, and so did I (lemmatise first, then stem).
* **Removal of digits, punctuation and special symbols:** done with regular expressions.
* **Twitter-specific clean-up:** remove URLs, @mentions and HTML entities (`&amp;`), and keep the hashtag word but drop the `#`.

### 3.3 Feature extraction
* **TF-IDF** = Term Frequency × Inverse Document Frequency. A word gets a high score if it appears often **in this tweet** but rarely **across all tweets**. "the" scores low; "delayed" scores high. Paper formula: TF(t,d) = count of t in d / words in d; IDF(t) = log(N / (DF(t)+1)). My settings: unigrams + bigrams, min_df = 2, max 10,000 features, sublinear TF (scikit-learn uses a smoothed IDF, a small variant of the same formula).
* **Word2Vec** turns each word into a dense 300-number vector so that similar words have similar vectors. It has two architectures. **CBOW** predicts a word from its context. **Skip-gram** predicts the context from the word. I trained a skip-gram model (300-d, window 5) on the training tweets. A tweet vector = **the average** of its word vectors.
* **BERT embeddings:** BERT turns tokens into IDs, IDs into vectors, then runs 12 layers of self-attention so each vector depends on the whole sentence (contextual). The final vector of the special **[CLS]** token represents the whole tweet and goes to the classifier.

### 3.4 The classifiers
* **Multinomial Naive Bayes:** uses Bayes' theorem P(class | words) ∝ P(words | class)·P(class), assuming the words are independent. Fast and good for word counts. It needs **non-negative** features, so for Word2Vec (which has negative values) I first scaled the features to [0,1] with MinMaxScaler.
* **Random Forest:** many decision trees. Each tree is trained on a bootstrap sample (bagging) and considers a random subset of features at each split. The final answer is a majority vote. Averaging reduces overfitting. I used 200 trees.
* **SVM:** finds the separating hyperplane with the **maximum margin**. The soft-margin objective is min ½‖w‖² + C·Σξᵢ (paper Eq. 9–10). For 3 classes it combines binary classifiers (one-vs-rest). I used a linear SVM (`LinearSVC`, C = 1), which is standard for high-dimensional sparse text.
* **Logistic Regression (multinomial):** a linear model with softmax that outputs a probability for each class.

### 3.5 BERT
* Bidirectional Encoder Representations from Transformers. BERT-base has 12 encoder layers, hidden size 768, 12 attention heads and about 110 M parameters. It is pre-trained on Wikipedia and BooksCorpus using masked-language-modelling.
* **Fine-tuning:** add one linear layer on top of [CLS], then train the whole network on our labelled tweets for a few epochs with a small learning rate (3e-5).
* **Self-attention:** Attention(Q,K,V) = softmax(QKᵀ/√dₖ)·V. Every token "looks at" every other token to decide its meaning ("plane" as aircraft or as a flat surface).
* **Attention mask:** 1 for real tokens and 0 for padding, so padding is ignored.
* **Loss:** cross-entropy, −Σ yᵢ log ŷᵢ.

### 3.6 Class imbalance and SMOTE
* The data is about 63% negative, 21% neutral and 16% positive. A model can score 63% by always predicting "negative", and minority classes get poor recall.
* **SMOTE** (Synthetic Minority Over-sampling Technique): for a minority sample, pick one of its k = 5 nearest minority neighbours and create a new synthetic point **on the line between them**: x_new = x + λ·(x_neighbour − x), with λ ∈ [0,1]. This repeats until the classes are balanced.
* SMOTE works on **numeric feature vectors** (after TF-IDF or Word2Vec), not on raw text.
* **Golden rule:** apply SMOTE **only to the training set**, after the split. If you apply it before the split, synthetic points made from a training tweet end up in the test set, so the test set "has seen" the training data. This is **data leakage**, and it gives over-optimistic scores.

### 3.7 Evaluation metrics
* **Accuracy** = (TP+TN)/all, the fraction of correct predictions.
* **Precision** (per class) = TP/(TP+FP): of the tweets predicted *positive*, how many really are?
* **Recall** (per class) = TP/(TP+FN): of the truly *positive* tweets, how many did we find?
* **F1** = 2·P·R/(P+R), the harmonic mean of precision and recall.
* **Macro average** = the plain mean over the 3 classes, so every class counts equally (good for imbalance). **Weighted average** weights each class by its size.
* **Confusion matrix:** rows are true classes and columns are predicted classes.
* With imbalanced data, **macro-F1 is more informative than accuracy**.

### 3.8 MLflow
MLflow is an open-source tool for managing the ML lifecycle.
* **Tracking:** an *experiment* contains *runs*. Each run stores **parameters** (inputs such as C = 1 or smote = True), **metrics** (outputs such as accuracy), **tags** (labels used for filtering) and **artifacts** (files: plots, the trained model).
* **Backend store:** where run metadata lives. I used SQLite (`mlflow.db`) because the Model Registry needs a database backend. **Artifact store:** where files live (`mlruns/`).
* **Models / flavours:** `mlflow.sklearn.log_model` saves the scikit-learn pipeline and `mlflow.transformers.log_model` saves the BERT model and tokenizer. Both can be reloaded through the generic `mlflow.pyfunc.load_model`.
* **Model Registry:** a central catalogue of named models with **versions**. I registered `airline-sentiment-ml` (best classical pipeline) and `airline-sentiment-bert` (best BERT). The best overall model gets the **alias** `champion` and the other gets `challenger`. Any program can then load it with `models:/airline-sentiment-bert@champion` without knowing file paths. This is how a model is promoted to testing or deployment. (Aliases replace the old "Staging/Production" stages, which newer MLflow versions deprecate.)
* **UI:** `mlflow ui --backend-store-uri sqlite:///mlflow.db` opens http://127.0.0.1:5000, where you can sort and compare runs, see charts and open the registry.

---

## 4. What I built: the pipeline step by step

```
Tweets.csv ──► Twitter clean-up ──► Emoji handling (Variant I / II / III)
                                          │
              ┌───────────────────────────┴──────────────────────────┐
              ▼                                                      ▼
  NLTK tokenise → stop-words → lemmatise → stem              (natural text kept)
              │                                                      │
     80:20 stratified split                              80:10:10 split (same test tweets)
              │                                                      │
  TF-IDF or Word2Vec (fit on TRAIN only)                  BERT tokenizer (WordPiece, ≤80)
              │                                                      │
  SMOTE on TRAIN only (Variants II/III)                   class-weighted loss (Variants II/III)
              │                                                      │
  MNB / RF / SVM / LR                                     fine-tune bert-base-uncased
              │                                                      │
              └──────────────► test metrics ◄────────────────────────┘
                                     │
                      MLflow: params, metrics, plots, models
                                     │
                  Model Registry: best ML + best BERT → champion
```

**Repository layout**
```
paper/                          the research paper + assignment PDF
data/Tweets.csv                 Twitter US Airline Sentiment dataset
src/emoji_dictionary.py         EMOJIXT-R custom dictionary + emoticon maps
src/preprocessing.py            cleaning, the 3 emoji strategies, NLTK pipeline
src/ml_utils.py                 TF-IDF / Word2Vec, 4 classifiers, metrics, plots
src/bert_utils.py               BERT fine-tuning (paper pseudo-code)
notebooks/Assignment2_Emoji_Sentiment_MLflow.ipynb   the full, executed notebook
results/                        CSV tables + figures
docs/                           this guide
```

### Key design decisions (and why). Know these well.

1. **Same split for every variant.** The same tweets are in train and test for Variants I, II and III, so any difference comes only from emoji handling or balancing.
2. **SMOTE inside an `imblearn` Pipeline.** `Pipeline([vectoriser, SMOTE, classifier])` fits the vectoriser and SMOTE on training data only. At prediction time SMOTE is automatically skipped. This prevents leakage, and the whole pipeline is the model I log to MLflow.
3. **In-built dictionary = `emoji` library (CLDR names).** The paper's in-built dictionary (Kaggle "emoji dictionary", ref. 36) uses the same Unicode CLDR short names, such as `red_heart` and `thumbs_up`.
4. **EMOJIXT-R.** The authors' EMOJIXT is copyrighted and **not published**, so I re-created it. It maps ~250 emojis (313 code points) and 35 emoticons to sentiment words, grouped by feeling (love, happiness, sad, angry, disappointed…), and covers all 121 distinct emojis in the dataset. It follows the paper's Fig. 1 examples exactly (❤️ love, 😊 happiness, 👍 like, 👏 great).
5. **Emoticons handled too.** `:)` becomes `smiling_face` (V-II) or *happiness* (V-III). The dataset has more emoticons than emojis (~370 emoticon vs ~1,000 emoji occurrences; 830 tweets contain at least one).
6. **Negations kept** in stop-word removal (justified in 3.2).
7. **BERT gets lightly cleaned text** (URLs and mentions removed, emojis converted) **without** stemming or stop-word removal. BERT was pre-trained on natural sentences, and stemming would produce words it never saw ("fli").
8. **BERT class balancing = class-weighted loss.** SMOTE cannot make new text. Random over-sampling (duplicating minority tweets) is the text equivalent, and duplicating a class k times equals multiplying its loss by k in expectation. Weights = N/(3·N_c).
9. **BERT epochs reduced from 10 to 2.** There is no GPU on my laptop: about 40 min per epoch on CPU, so 10 epochs × 3 variants would take ~20 hours. The original BERT paper recommends 2–4 epochs for fine-tuning, and the checkpoint with the best validation accuracy is kept. The notebook switches to 10 epochs automatically if a GPU is present.
10. **Dynamic padding.** Each batch is padded only to its longest tweet. The longest tweet is 67 tokens (< 80), so nothing is truncated and padding is masked out. The results are identical to padding to 80, at about twice the speed.
11. **Extra ablations** (the assignment explicitly mentions ablation experiments):
    * every variant **with and without SMOTE**, to separate the emoji effect from the SMOTE effect;
    * **SMOTE before vs. after the split**, to test whether the paper's big jump is caused by leakage;
    * **accuracy on emoji tweets only**, because emoji handling can only change those tweets.

---

## 5. MLflow: what is logged

* **Experiment:** `Emoji-Sentiment-Airline-KhanEtAl2025`
* **Runs:** 48 main ML runs + 16 leakage-ablation runs + 3 BERT runs = **67 runs**
* **Run name pattern:** `V{variant}-{feature}-{model}[-SMOTE][-leaky]`, e.g. `VIII-TFIDF-RF-SMOTE`
* **Tags:** family (ML/BERT), variant, feature, model, protocol (correct/leaky)
* **Params:** emoji_strategy, smote, protocol, test_size, seed, all vectoriser and classifier hyper-parameters; for BERT: max_len, batch_size, learning_rate, epochs, paper_epochs, optimizer, class_weights, best_epoch
* **Metrics:** accuracy, precision/recall/F1 per class, macro & weighted P/R/F1, accuracy_emoji_subset, accuracy_no_emoji_subset, train_time_sec; BERT also has **per-epoch** train/val loss and accuracy (shown as curves in the UI)
* **Artifacts:** confusion-matrix PNG for every run; the trained pipeline for every main ML run; the BERT model for the best BERT run
* **Registry:** `airline-sentiment-ml` v1, `airline-sentiment-bert` v1, with aliases `champion` / `challenger`, a description, and tag `stage=testing`
* **Testing environment:** the notebook loads `models:/<name>@champion`, re-evaluates it on the test set and predicts new example tweets.

**How to open the UI for your screenshot**
```bash
cd "<repo folder>"
.venv\Scripts\activate          # or your own Python environment
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000
```
Good screenshot: the experiment's run table with the columns *accuracy* and *f1_macro* visible and sorted by accuracy. If you are allowed more than one, also show the **Models** tab with the registered models and the `champion` alias.

---

## 6. My results

### 6.1 Dataset facts I found
* 14,640 tweets: 9,178 negative (62.7%), 3,099 neutral (21.2%), 2,363 positive (16.1%).
* **830 tweets (5.7%) contain at least one emoji or emoticon.** The paper says 794 (~6%); the small difference is because I also detect text emoticons such as `:)`.
* 121 different emojis occur. The most common are 🙏 😂 ✈ 😭 👍 😡 😢 ❤ 😊 👏. Emoticons: `:)` (145×), `:(` (88×), `;)` (36×)…
* Splits: ML train 11,712 / test 2,928 (175 emoji tweets in test). BERT train 11,712 / val 1,464 / test 1,464 (98 emoji tweets).

### 6.2 Main table (paper configurations, TF-IDF; same format as the paper's Table 2)
Paper configurations: Variant I without SMOTE; Variants II/III with SMOTE (applied correctly, on train only).

| Model | Acc | P-pos | P-neg | P-neu | R-pos | R-neg | R-neu | F1-pos | F1-neg | F1-neu | macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SVM (VI) | 79.1% | 0.75 | 0.84 | 0.63 | 0.61 | 0.91 | 0.58 | 0.67 | 0.88 | 0.60 | 0.717 |
| SVM (VII) | 78.2% | 0.66 | 0.87 | 0.62 | 0.66 | 0.88 | 0.60 | 0.66 | 0.87 | 0.61 | 0.713 |
| SVM (VIII) | 77.7% | 0.66 | 0.86 | 0.60 | 0.66 | 0.87 | 0.59 | 0.66 | 0.87 | 0.60 | 0.708 |
| LR (VI) | 79.5% | 0.82 | 0.82 | 0.67 | 0.55 | 0.95 | 0.53 | 0.66 | 0.88 | 0.59 | 0.711 |
| LR (VII) | 78.8% | 0.68 | 0.88 | 0.61 | 0.68 | 0.87 | 0.63 | 0.68 | 0.87 | 0.62 | 0.724 |
| LR (VIII) | 78.8% | 0.67 | 0.88 | 0.61 | 0.69 | 0.87 | 0.62 | 0.68 | 0.87 | 0.62 | 0.725 |
| RF (VI) | 78.1% | 0.80 | 0.81 | 0.65 | 0.55 | 0.93 | 0.52 | 0.65 | 0.86 | 0.58 | 0.699 |
| RF (VII) | 78.0% | 0.75 | 0.84 | 0.61 | 0.62 | 0.88 | 0.60 | 0.68 | 0.86 | 0.60 | 0.714 |
| RF (VIII) | 78.2% | 0.74 | 0.85 | 0.61 | 0.63 | 0.88 | 0.61 | 0.68 | 0.86 | 0.61 | 0.718 |
| MNB (VI) | 71.7% | 0.90 | 0.70 | 0.72 | 0.33 | 0.99 | 0.20 | 0.48 | 0.82 | 0.32 | 0.542 |
| MNB (VII) | 77.4% | 0.65 | 0.87 | 0.60 | 0.71 | 0.86 | 0.57 | 0.68 | 0.86 | 0.59 | 0.709 |
| MNB (VIII) | 77.3% | 0.64 | 0.86 | 0.61 | 0.71 | 0.86 | 0.56 | 0.67 | 0.86 | 0.58 | 0.706 |
| **BERT (VI)** | **84.0%** | 0.78 | 0.90 | 0.69 | 0.78 | 0.91 | 0.68 | 0.78 | 0.91 | 0.69 | **0.792** |
| BERT (VII) | 83.2% | 0.75 | 0.93 | 0.66 | 0.81 | 0.87 | 0.73 | 0.78 | 0.90 | 0.69 | 0.789 |
| BERT (VIII) | 83.2% | 0.76 | 0.92 | 0.65 | 0.79 | 0.88 | 0.73 | 0.77 | 0.90 | 0.69 | 0.787 |

**Best classical model overall:** TF-IDF + LR, Variant III, without SMOTE: **79.9%**. It is registered as `airline-sentiment-ml`.
**Best model overall:** BERT Variant I: **84.0%**. It is registered as `airline-sentiment-bert` with the alias `champion`.

### 6.3 Ablation: emoji strategy × SMOTE (average over all 8 ML configurations)
| | Variant I | Variant II | Variant III |
|---|---|---|---|
| Accuracy, no SMOTE | 75.51% | 75.84% | 75.75% |
| Accuracy, with SMOTE | 75.76% | 76.25% | 76.22% |
| Macro-F1, no SMOTE | 0.628 | 0.633 | 0.630 |
| Macro-F1, with SMOTE | 0.693 | 0.698 | 0.698 |
| **Accuracy on emoji tweets only** (no SMOTE) | **64.0%** | **68.8%** | **66.9%** |
| Accuracy on non-emoji tweets (no SMOTE) | 76.2% | 76.3% | 76.3% |

How to read it:
* **Emoji handling:** about +0.3 points overall, but **+3–5 points on emoji tweets**. Non-emoji tweets are unchanged, as expected. **The paper's idea works where it can work.**
* **SMOTE:** almost no change in accuracy, but **+0.065 macro-F1**. Minority-class recall goes up and negative recall goes down.
* **TF-IDF beats Word2Vec** by about 3.4 points on average (77.6% vs 74.2%).

### 6.4 Leakage ablation (SMOTE before the split, Variants II/III, TF-IDF)
| Model | Correct protocol | SMOTE before split | Paper |
|---|---|---|---|
| RF | 78.0 / 78.2 | **89.3 / 89.7** | 85 / 85 |
| SVM | 78.2 / 77.7 | 87.0 / 86.7 | 74 / 74 |
| LR | 78.8 / 78.8 | 84.2 / 84.3 | 75 / 75 |
| MNB | 77.4 / 77.3 | 82.4 / 82.0 | 81 / 80 |

Even Word2Vec + RF jumps from 78% to 89.5%. The gain comes from leakage, not from better features.

### 6.5 BERT learning curves
| Variant | Epoch 1 val acc | Epoch 2 val acc | Epoch 1 → 2 val loss | Test acc |
|---|---|---|---|---|
| I | 84.2% | 85.0% | 0.419 → 0.443 (rising) | 84.0% |
| II | 82.5% | 84.6% | 0.459 → 0.458 (flat) | 83.2% |
| III | 82.7% | 83.5% | 0.439 → 0.451 (rising) | 83.2% |

Training accuracy reached about 90% while validation stayed around 84–85%, and validation loss started rising. That is the beginning of overfitting, so more epochs would not help much.

![Learning curves](../results/figures/bert_learning_curves.png)

---

## 7. Comparison with the paper (Part 3 of the assignment)

![Paper vs ours](../results/figures/paper_vs_ours.png)

### 7.1 What matched
* The ranking: **BERT > classical ML**, TF-IDF > Word2Vec, and RF/LR/SVM > MNB.
* **BERT Variant I: 84.0% vs 85%**, within 1 point.
* **The emoji idea:** converting emojis to words improves accuracy on emoji tweets compared with deleting them.
* The shape of the Variant I per-class results: high negative recall and low positive/neutral recall, e.g. MNB-VI recall 0.33 / 0.99 / 0.20 (ours) vs 0.17 / 0.99 / 0.14 (paper).

### 7.2 What did not match, and why (memorise this part)
1. **My Variant I baselines are 5–7 points higher than the paper's.** The paper's baselines look weak or untuned. Mine use standard settings (bigrams, sublinear TF, negations kept) and give typical values for this dataset (78–80%).
2. **The paper's big jump from Variant I to Variants II/III (RF 73 → 85, MNB 67 → 81) does not appear in my correct experiments.** I see about ±1 point. Evidence that it is **data leakage from SMOTE applied before splitting**:
   * My "SMOTE before split" ablation reproduces the jump (RF 89.7%).
   * Emojis can't explain it. Only 5.7% of tweets have emojis, so even perfect handling of every one could add at most about 6 points.
   * **The paper's own numbers imply a balanced test set.** For RF Variant II the paper reports recalls of 0.89 / 0.81 / 0.85 and accuracy 0.85. The plain average (0.89+0.81+0.85)/3 = 0.85 matches. On the real, imbalanced test set (63% negative), accuracy would be the *weighted* average: 0.16·0.89 + 0.63·0.81 + 0.21·0.85 ≈ 0.83. A balanced test set is only possible if the data was over-sampled **before** the split.
   * The paper's block diagram (Fig. 2) shows *Data augmentation → Balanced tweets → features*, i.e. balancing before splitting.
3. **BERT Variants II/III: paper 91–92% vs mine 83.2%.**
   * If they duplicated tweets before splitting, exact copies of test tweets were in training, which is an even stronger leak.
   * My class weighting re-balances predictions, so accuracy drops slightly but macro-F1 stays the same (0.792 / 0.789 / 0.787).
   * I trained 2 epochs, not 10, but my validation loss was already rising, so 10 epochs would not add 8 points.
   * The paper's own Table 3 cites another BERT result of 83% on this dataset (Patel et al.), the same as mine.
4. **Variant III vs II:** the paper finds III slightly better. Mine are tied. My dictionary is a re-creation, and 1 emoji tweet = 0.03 points overall, so these differences are noise.
5. **Small errors in the paper:** "14,460 reviews" (it's 14,640). The text says MNB 80%/81% but Table 2 says 81%/80%. The BERT section points to the "Word2Vec section" for its algorithm. No random seed, TF-IDF settings or cross-validation are reported.

### 7.3 One-paragraph summary (say this in the viva)
> "I implemented all three variants with four ML classifiers and BERT, and tracked 67 runs in MLflow. BERT was best at 84%, matching the paper's Variant I result. Converting emojis to words helped on emoji tweets by 3 to 5 points, but because only 6% of tweets contain emojis the overall gain was small. I could not reproduce the paper's 85% for RF and 92% for BERT with a correct protocol. When I applied SMOTE before the train/test split, as the paper's diagram suggests, I got 89.7% for RF. The paper's per-class numbers also imply a balanced test set. So I believe most of their improvement comes from data leakage, not from the emojis."

---

## 8. Honest limitations of my work
* BERT trained for 2 epochs on CPU, not 10.
* EMOJIXT-R is a re-creation, not the original EMOJIXT.
* A single 80:20 split (as in the paper), with no cross-validation. Differences below about 1 point are noise (1 point ≈ 29 test tweets).
* No hyper-parameter tuning; standard defaults were used, as the paper reports none.
* Training time logged for BERT Variants II/III includes two periods when the laptop was asleep.

---

## 9. Files to show during the viva
1. `notebooks/Assignment2_Emoji_Sentiment_MLflow.ipynb`: scroll through sections 2 → 13. Key cells: Fig. 1 reproduction (section 3), Table 2 (7.1), emoji-subset analysis (7.4), BERT (8), leakage ablation (9), registry (10), discussion (12).
2. The MLflow UI (`mlflow ui --backend-store-uri sqlite:///mlflow.db`):
   * **Training runs** shows 67 runs. Add the accuracy and f1_macro columns and sort.
   * Select runs, then **Compare** to see the parameter vs metric plots.
   * Open the **VI-BERT** run, then **Model metrics** to see the epoch curves.
   * **Models** (Registry) shows `airline-sentiment-bert` v1 @champion and `airline-sentiment-ml` v1 @challenger.
3. `src/preprocessing.py`: the `handle_emojis()` function is the heart of the paper.
4. `src/emoji_dictionary.py`: EMOJIXT-R.

---

## 10. Viva preparation: likely questions with model answers

### A. About the paper
**Q1. What is the paper about, in one sentence?**
Instead of deleting emojis when cleaning tweets, it converts them into words (tag names or sentiment words) and shows that ML classifiers and BERT classify airline-tweet sentiment better that way.

**Q2. What are the three variants?**
I: emojis removed, no balancing. II: emojis replaced by built-in dictionary names (`red_heart`), plus SMOTE. III: emojis replaced by sentiment words from the custom EMOJIXT dictionary (*love*), plus SMOTE.

**Q3. Which dataset, and what are its properties?**
Twitter US Airline Sentiment from Kaggle (CrowdFlower, Feb 2015). 14,640 tweets about 6 US airlines in 3 classes: 9,178 negative, 3,099 neutral, 2,363 positive, so it is imbalanced. About 6% of the tweets contain emojis or emoticons.

**Q4. What does the paper claim?**
RF 85% and BERT 92% accuracy (Variant III), beating previous work by about 9%.

**Q5. What is EMOJIXT?**
The authors' copyrighted dictionary of 250 emojis mapped to sentiment words. It is not published, so I built **EMOJIXT-R** with the same idea and the paper's Fig. 1 examples.

### B. About my implementation
**Q6. Walk me through your pipeline.**
Load → clean (URLs, mentions, HTML, #) → handle emojis by variant → lowercase, remove digits and punctuation → NLTK tokenise → stop-words (keep negations) → lemmatise → stem → stratified 80:20 split → TF-IDF or Word2Vec fit on train → SMOTE on train (V-II/III) → MNB/RF/SVM/LR → metrics → MLflow. BERT gets the emoji-converted text without stemming, uses an 80:10:10 split and is fine-tuned.

**Q7. Why do you keep "not", "no" and "never" when removing stop-words?**
They flip sentiment. "not happy" would become "happy" and be misclassified. NLTK's default list contains them, so I removed them from that list.

**Q8. Why does BERT not get stemmed, stop-word-free text?**
BERT was pre-trained on natural sentences with its own WordPiece vocabulary. Stems like "fli" or "servic" are not real words, and function words carry context that self-attention uses.

**Q9. Why can't SMOTE be used for BERT? What did you do instead?**
SMOTE interpolates numeric feature vectors. You can't interpolate between two sentences and get a sentence. The text-level equivalent is random over-sampling (duplicating minority tweets). I used a class-weighted cross-entropy loss, which has the same expected effect (duplicating a class k times = weighting its loss by k) and doesn't make each epoch twice as long.

**Q10. How does SMOTE work?**
For a minority sample x, choose one of its k = 5 nearest minority neighbours x_nn and create x_new = x + λ(x_nn − x) with random λ in [0,1]. Repeat until all classes are as large as the majority class.

**Q11. Where exactly do you apply SMOTE, and why there?**
Only on the training set, after vectorisation, inside an imblearn Pipeline. If you apply it before the split, synthetic samples created from training tweets fall into the test set. That is data leakage, and the test score becomes over-optimistic.

**Q12. How did you implement Word2Vec, and how do you get a tweet vector?**
Gensim skip-gram, 300 dimensions, window 5, min_count 2, 20 epochs, trained on the training tweets only. A tweet vector is the mean of its word vectors (zeros if no word is known).

**Q13. Why did MNB need MinMaxScaler with Word2Vec?**
Multinomial NB models counts, so features must be ≥ 0. Word2Vec averages contain negative numbers, so I scaled them to [0,1].

**Q14. Why LinearSVC rather than an RBF SVM?**
Text features are high-dimensional and sparse (10,000 TF-IDF columns), so classes are close to linearly separable. A linear SVM is the standard choice there and is far faster on 20k+ samples.

**Q15. What hyper-parameters did you use for BERT, and how do they compare with the paper's?**
Same as the paper: bert-base-uncased, max length 80, batch 16, learning rate 3e-5, Adam (AdamW with weight decay 0, linear warm-up/decay), split 80:10:10, best epoch chosen on validation accuracy. One difference: 2 epochs instead of 10, because I had no GPU.

**Q16. Isn't 2 epochs too few?**
Devlin et al. (the original BERT paper) recommend 2–4 epochs for fine-tuning. My validation curve already flattens after epoch 1–2, and more epochs on a small dataset mostly overfit. The paper's own curves (Figs. 7–8) also flatten early. The notebook automatically uses 10 epochs when a GPU is available.

**Q17. What is dynamic padding, and does it change the results?**
Each batch is padded only to its longest sequence instead of to 80. The attention mask makes BERT ignore padding, and no tweet exceeds 67 tokens, so the outputs are mathematically the same. It only saves compute.

**Q18. Explain BERT's architecture and how classification works.**
12 Transformer encoder layers, hidden size 768, 12 heads, ~110 M parameters. The input is [CLS] tokens [SEP]. Each layer has multi-head self-attention (softmax(QKᵀ/√d)V) plus a feed-forward network, with residual connections and layer norm. The final [CLS] vector goes to a linear layer, then softmax over 3 classes, with cross-entropy loss. The whole network is fine-tuned.

**Q19. Why bert-base-uncased?**
The paper says "BERT-base". Uncased is the most common checkpoint, and tweet capitalisation is noisy anyway.

### C. About MLflow
**Q20. What is MLflow, and what did you log?**
An open-source ML lifecycle tool. For each run I logged parameters (variant, emoji strategy, SMOTE, all hyper-parameters), metrics (accuracy, per-class and macro P/R/F1, emoji-subset accuracy, time, per-epoch BERT curves), tags (for filtering), artifacts (confusion matrix) and the model itself.

**Q21. Difference between a parameter, a metric, a tag and an artifact?**
A parameter is an input setting (logged once). A metric is a numeric result; it can have steps, e.g. per epoch. A tag is a free label for searching or grouping. An artifact is any file (plot, model, JSON).

**Q22. Why did you use SQLite instead of the default file store?**
The Model Registry needs a database-backed tracking store, and SQLite is the simplest one.

**Q23. What is the Model Registry, and how did you use it?**
A central store of named, versioned models. I registered the best classical pipeline as `airline-sentiment-ml` and the best BERT as `airline-sentiment-bert`. I gave the better one the alias `champion` and the other `challenger`, added descriptions and a `stage=testing` tag, then loaded `models:/...@champion` with `mlflow.pyfunc.load_model` and evaluated it. That simulates promoting a model to a testing or deployment environment.

**Q24. What is a model "flavour"?**
The format MLflow uses to save a library's model: `sklearn`, `transformers`, `pytorch` and so on. Every flavour can also be loaded through the generic `pyfunc` interface, which has a single `.predict()`.

**Q25. Why log the whole pipeline instead of just the classifier?**
At serving time you need the same vectoriser (and the same vocabulary) as in training. Logging the pipeline guarantees raw preprocessed text goes in and a label comes out, with no training/serving skew. SMOTE is automatically skipped at prediction time.

**Q26. How would you compare runs in the UI?**
Open the experiment, add the accuracy and f1_macro columns, sort, select several runs and click *Compare*. That gives parallel-coordinates and scatter plots of parameters vs. metrics, and the BERT runs show epoch curves.

### D. Results and comparison
**Q27. Did you reproduce the paper's numbers?**
Partly. BERT Variant I matched (84.0% vs 85%). My Variant I ML baselines are 5–7 points **higher** than the paper's (e.g. LR 79.5% vs 73%). My Variant II/III results (RF 78%, BERT 83.2%) are **lower** than the paper's (85%, 92%). The paper's big jump from Variant I to II/III does not appear when SMOTE is applied correctly, but it does appear (RF 89.7%) when SMOTE is applied before the split.

**Q28. Why might the paper's results be higher?**
(1) Likely data leakage: their block diagram shows augmentation before feature extraction and splitting, my "SMOTE before split" ablation reproduces their large gains, and their own per-class recalls average to exactly their accuracy (0.89+0.81+0.85)/3 = 0.85, which is only possible on a balanced (over-sampled) test set. On the real test set it would be about 0.83. (2) Their EMOJIXT may differ from mine. (3) Unreported details: TF-IDF settings, random seed, single split, no cross-validation. (4) Under leakage the test set is also balanced, which changes what accuracy measures.

**Q29. Can emojis alone explain a 12-point accuracy gain?**
No. Only about 6% of tweets contain emojis or emoticons. Even if emoji handling fixed every one of those tweets, accuracy could rise by at most about 6 points, and in practice many emoji tweets are already classified correctly from their words. So the 73% → 85% jump in the paper must come mostly from something else, i.e. SMOTE and the way it was applied.

**Q30. Did emoji handling help in your experiments?**
Yes, where it can. On the 175 emoji tweets of the test set, average ML accuracy rose from 64.0% (emojis removed) to 68.8% (Variant II) and 66.9% (Variant III). On non-emoji tweets nothing changed (76.2–76.3%). Overall, that is only about +0.3 points, because only 5.7% of tweets have emojis. Variants II and III were practically tied. In principle, sentiment words (III) share features with ordinary words like "love" and "angry", while tag names (II) like `enraged_face` are new tokens the model learns separately.

**Q31. Did SMOTE help?**
It barely changes accuracy (+0.25 points on average) but raises macro-F1 from 0.63 to 0.69, mostly for MNB (macro-F1 0.54 → 0.71). Recall of positive and neutral goes up and negative recall goes down. For example, RF-TFIDF-V3 neutral recall goes 0.52 → 0.61 and negative 0.93 → 0.88. That is the expected trade-off.

**Q32. Why does accuracy alone mislead here?**
With 63% negatives, a model that always says "negative" gets 63%. Macro-F1 weights each class equally and exposes poor minority-class performance.

**Q33. What would you do with more time or compute?**
Train BERT for the full 10 epochs on a GPU, use stratified 5-fold cross-validation with mean ± std, tune hyper-parameters with MLflow-tracked grid search, try twitter-specific models (BERTweet, twitter-RoBERTa), learn emoji embeddings (emoji2vec), and test cross-domain generalisation (the paper's future work).

**Q34. What is the most important thing you learned?**
How to separate the effect of each component with ablations (emoji handling vs. augmentation vs. evaluation protocol), and how evaluation mistakes such as resampling before splitting can inflate published results. Experiment tracking makes such comparisons systematic and reproducible.

### E. Quick definitions (one-liners)
* **Overfitting:** the model memorises training data and does worse on new data.
* **Stratified split:** each split keeps the same class proportions as the full dataset.
* **Fine-tuning:** continue training a pre-trained model on your task with a small learning rate.
* **Transfer learning:** reuse knowledge from a model trained on a large corpus.
* **Softmax:** turns logits into probabilities that sum to 1.
* **Cross-entropy:** −log of the probability the model gave to the correct class.
* **Bagging:** train each model on a bootstrap sample and average or vote.
* **Bigram:** two consecutive words ("not good").
* **CLDR:** Unicode Common Locale Data Repository; it defines official emoji names.
* **Data leakage:** information from the test set influences training, which inflates scores.
* **Ablation study:** remove or change one component at a time to measure its contribution.

---

## 11. One-page cheat sheet (read just before the viva)
* **Paper:** Khan, Majumdar, Mondal, Sci. Reports 2025. Emoji-aware sentiment analysis on US airline tweets. Three variants: remove / CLDR tag words + SMOTE / EMOJIXT sentiment words + SMOTE.
* **Data:** 14,640 tweets; 63% neg, 21% neu, 16% pos; 5.7% contain emojis or emoticons.
* **Preprocessing:** clean → emoji handling → lowercase, strip digits and punctuation → NLTK tokenise → stop-words (negations kept) → WordNet lemmatise → Porter stem.
* **Features:** TF-IDF (1–2-grams, 10k features) or Word2Vec skip-gram 300-d (averaged).
* **Models:** MNB, RF (200 trees), LinearSVC, LR; BERT-base-uncased (len 80, batch 16, lr 3e-5, Adam, 2 epochs on CPU).
* **Splits:** 80:20 (ML) and 80:10:10 (BERT); SMOTE on train only; seed 42.
* **MLflow:** SQLite backend, 67 runs, params/metrics/tags/artifacts/models; registry `airline-sentiment-bert@champion`, `airline-sentiment-ml@challenger`; loaded via `models:/…@champion`.
* **Results:** BERT 84.0 / 83.2 / 83.2%; best ML 79.9% (LR); RF 78.1 / 78.0 / 78.2%. Paper: BERT 85 / 91 / 92%, RF 73 / 85 / 85%.
* **Emojis:** +3–5 points on emoji tweets, ≈ +0.3 overall.
* **SMOTE:** about the same accuracy, macro-F1 0.63 → 0.69.
* **Leakage:** SMOTE before the split puts RF at 89.7%, which reproduces the paper's inflated gain. The paper's recalls imply a balanced test set.
* **Deviations:** EMOJIXT re-created; BERT 2 epochs; class-weighted loss for BERT instead of SMOTE; negations kept.

