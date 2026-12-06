"""
BERT-base fine-tuning for 3-class sentiment (paper Section "BERT model").

Paper hyper-parameters: max token length 80, batch size 16, 10 epochs,
learning rate 3e-5, Adam optimiser, split 80:10:10 (train / val / test).
The [CLS] hidden state -> linear layer -> softmax -> cross-entropy loss
is exactly what `BertForSequenceClassification` implements.
"""
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (BertForSequenceClassification, BertTokenizerFast,
                          get_linear_schedule_with_warmup)

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
MODEL_NAME = "bert-base-uncased"


def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class TweetDataset(torch.utils.data.Dataset):
    """Steps 1-3 of the pseudo-code: tokens -> token ids (truncated at max_len)."""
    def __init__(self, tokenizer, texts, labels, max_len):
        self.ids = tokenizer(list(texts), truncation=True, max_length=max_len)["input_ids"]
        self.y = [LABEL2ID[l] for l in labels]
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.ids[i], self.y[i]


def collate(batch, pad_id=0):
    """Dynamic padding: pad each batch only to its longest tweet and build the
    attention mask (1 = real token, 0 = padding). Because padded positions are
    masked out, this gives the same result as padding everything to 80 tokens,
    but is ~2x faster on CPU (mean tweet length is 29 tokens, max 67)."""
    L = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (seq, _) in enumerate(batch):
        ids[i, :len(seq)] = torch.tensor(seq); mask[i, :len(seq)] = 1
    return ids, mask, torch.tensor([y for _, y in batch])


def encode(tokenizer, texts, labels, max_len):
    return TweetDataset(tokenizer, texts, labels, max_len)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, losses = [], []
    for ids, mask, y in loader:
        out = model(input_ids=ids, attention_mask=mask, labels=y)
        losses.append(out.loss.item() * len(y))
        preds.append(out.logits.argmax(-1))
    preds = torch.cat(preds).numpy()
    return preds, float(np.sum(losses) / len(preds))


def fine_tune(train_df, val_df, out_dir, max_len=80, batch_size=16, epochs=10,
              lr=3e-5, seed=42, class_weights=None, log=print):
    """Fine-tunes BERT and keeps the epoch with the best validation accuracy.
    Returns history (per-epoch train/val loss & accuracy). If `out_dir` already
    holds a finished model, training is skipped and the saved history returned
    (lets the notebook be re-run without another multi-hour CPU training)."""
    hist_path = os.path.join(out_dir, "history.json")
    if os.path.exists(hist_path):
        log(f"[cache] found fine-tuned model in {out_dir} - skipping training")
        with open(hist_path) as f:
            return json.load(f)

    set_seed(seed)
    tok = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID)
    train_ds = encode(tok, train_df.text_bert, train_df.label, max_len)
    val_ds = encode(tok, val_df.text_bert, val_df.label, max_len)
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=64, collate_fn=collate)
    # class-weighted cross-entropy (balancing for Variants II/III); None = plain CE
    w = None if class_weights is None else torch.tensor([class_weights[ID2LABEL[i]] for i in range(3)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)  # = Adam
    total = len(train_dl) * epochs
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)

    hist = {"epoch": [], "train_loss": [], "train_accuracy": [], "val_loss": [],
            "val_accuracy": [], "epoch_seconds": []}
    best_acc = -1
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, n_correct, n_seen = 0.0, 0, 0
        for step, (ids, mask, y) in enumerate(train_dl, 1):
            out = model(input_ids=ids, attention_mask=mask)             # steps 4-7: [CLS] -> logits
            loss = loss_fn(out.logits, y)                               # step 8: softmax + cross-entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); sched.step(); optim.zero_grad()
            run_loss += loss.item() * len(y)
            n_correct += (out.logits.argmax(-1) == y).sum().item()
            n_seen += len(y)
            if step % 100 == 0:
                log(f"  epoch {ep} step {step}/{len(train_dl)} "
                    f"loss={run_loss / n_seen:.4f} acc={n_correct / n_seen:.4f} "
                    f"({time.time() - t0:.0f}s)")
        tr_loss, tr_acc = run_loss / n_seen, n_correct / n_seen
        val_pred, val_loss = predict(model, val_dl)
        val_acc = float((val_pred == np.array(val_ds.y)).mean())
        secs = time.time() - t0
        for k, v in zip(hist, [ep, tr_loss, tr_acc, val_loss, val_acc, secs]):
            hist[k].append(v)
        log(f"epoch {ep}: train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({secs / 60:.1f} min)")
        if val_acc > best_acc:
            best_acc = val_acc
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    hist["best_epoch"] = int(np.argmax(hist["val_accuracy"]) + 1)
    with open(hist_path, "w") as f:
        json.dump(hist, f, indent=1)
    return hist


def load_and_predict(model_dir, texts, max_len=80):
    tok = BertTokenizerFast.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    ds = encode(tok, texts, ["negative"] * len(texts), max_len)
    preds, _ = predict(model, DataLoader(ds, batch_size=64, collate_fn=collate))
    return [ID2LABEL[int(p)] for p in preds], model, tok
