"""
Feature extraction, classifiers and evaluation helpers for the classical ML
part of the paper (TF-IDF / Word2Vec + MNB, RF, SVM, LR).
"""
import numpy as np
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

LABELS = ["positive", "negative", "neutral"]          # order used in the paper's Table 2
SEED = 42


# ---------------------------------------------------------------- features
class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    """Trains a 300-d Word2Vec (skip-gram) on the training texts and turns every
    document into the average of its word vectors (paper: 'Word2Vec with dimension 300')."""

    def __init__(self, vector_size=300, window=5, min_count=2, sg=1, epochs=20, seed=SEED):
        self.vector_size, self.window, self.min_count = vector_size, window, min_count
        self.sg, self.epochs, self.seed = sg, epochs, seed

    def fit(self, X, y=None):
        sentences = [doc.split() for doc in X]
        self.w2v_ = Word2Vec(sentences, vector_size=self.vector_size, window=self.window,
                             min_count=self.min_count, sg=self.sg, epochs=self.epochs,
                             seed=self.seed, workers=1)
        return self

    def transform(self, X):
        kv = self.w2v_.wv
        out = np.zeros((len(X), self.vector_size), dtype=np.float32)
        for i, doc in enumerate(X):
            vecs = [kv[w] for w in doc.split() if w in kv]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out


def make_vectorizer(name: str):
    if name == "TFIDF":
        # unigrams + bigrams, words seen in >=2 tweets; token pattern keeps emoji tags like red_heart
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000,
                               sublinear_tf=True, token_pattern=r"(?u)\b\w\w+\b")
    if name == "W2V":
        return Word2VecVectorizer()
    raise ValueError(name)


def make_classifier(name: str, feature: str):
    if name == "MNB":
        clf = MultinomialNB(alpha=1.0)
        # MNB needs non-negative inputs; averaged Word2Vec vectors can be negative
        return make_pipeline(MinMaxScaler(), clf) if feature == "W2V" else clf
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
    if name == "SVM":
        return LinearSVC(C=1.0, max_iter=5000, random_state=SEED)
    if name == "LR":
        return LogisticRegression(max_iter=3000, C=1.0, random_state=SEED)  # multinomial (softmax) LR
    raise ValueError(name)


CLASSIFIER_PARAMS = {
    "MNB": {"alpha": 1.0},
    "RF": {"n_estimators": 200, "criterion": "gini", "max_depth": None},
    "SVM": {"kernel": "linear (LinearSVC)", "C": 1.0},
    "LR": {"solver": "lbfgs (multinomial)", "C": 1.0, "max_iter": 3000},
}
FEATURE_PARAMS = {
    "TFIDF": {"ngram_range": "(1,2)", "min_df": 2, "max_features": 10000, "sublinear_tf": True},
    "W2V": {"vector_size": 300, "window": 5, "min_count": 2, "architecture": "skip-gram", "w2v_epochs": 20},
}


# ---------------------------------------------------------------- metrics
def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy + per-class precision / recall / F1 (paper's Table 2) + macro & weighted averages."""
    m = {"accuracy": accuracy_score(y_true, y_pred)}
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    for i, lab in enumerate(LABELS):
        m[f"precision_{lab}"], m[f"recall_{lab}"], m[f"f1_{lab}"] = p[i], r[i], f[i]
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        m[f"precision_{avg}"], m[f"recall_{avg}"], m[f"f1_{avg}"] = p, r, f
    return {k: float(v) for k, v in m.items()}


def plot_confusion(y_true, y_pred, title: str, path: str):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
