"""Frozen LLM/encoder embeddings vs TF-IDF on Roman Urdu sentiment (CPU only).
Run: python roman_urdu_embeddings.py   (dataset downloads from Hugging Face)
"""
import subprocess, sys, time, re, json, resource, random
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)
import numpy as np, pandas as pd, torch, torch.nn as nn
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from transformers import AutoTokenizer, AutoModel

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LABELS = ["Positive", "Negative", "Neutral"]
L2I = {l: i for i, l in enumerate(LABELS)}
R = []
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

def norm(t):
    t = t.lower()
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"(.)\1+", r"\1", t)  # collapse repeated letters: achha/accha -> acha
    return re.sub(r"\s+", " ", t).strip()

def add(name, setting, y, p, secs=None, extra=""):
    r = dict(model=name, setting=setting, n_test=len(y), acc=round(accuracy_score(y, p), 3),
             macro_f1=round(f1_score(y, p, average="macro"), 3), embed_sec=None if secs is None else round(secs),
             peak_rss_gb=round(rss(), 2), note=extra)
    R.append(r); print(json.dumps(r), flush=True)

ds = load_dataset("community-datasets/roman_urdu")["train"]
names = ds.features["sentiment"].names
df = pd.DataFrame({"text": ds["sentence"], "label": [names[i] for i in ds["sentiment"]]})
df["text"] = df.text.astype(str).str.strip()
df = df[(df.text.str.len() > 0) & df.label.isin(LABELS)].reset_index(drop=True)
df["norm"] = df.text.map(norm)
df["y"] = df.label.map(L2I)
print("rows", len(df), df.label.value_counts().to_dict(), flush=True)

# README-style split 70/10/20 stratified on the full data
idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.2, stratify=df.y, random_state=SEED)
tr, va = train_test_split(tr, test_size=0.125, stratify=df.y[tr], random_state=SEED)
print("split", len(tr), len(va), len(te), flush=True)
# 6000-row subset (same 70/10/20 scheme) so the 0.5B LLM is affordable on CPU
sub = np.array(sorted(train_test_split(idx, train_size=6000, stratify=df.y, random_state=SEED)[0]))
str_, ste = train_test_split(sub, test_size=0.2, stratify=df.y[sub], random_state=SEED)
str_, sva = train_test_split(str_, test_size=0.125, stratify=df.y[str_], random_state=SEED)
print("subset split", len(str_), len(sva), len(ste), flush=True)

def tfidf(col, a, b, tag):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = v.fit_transform(df[col][a]); m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, df.y[a])
    add("TF-IDF+LogReg", tag, df.y[b], m.predict(v.transform(df[col][b])))

tfidf("text", tr, te, "raw | full"); tfidf("norm", tr, te, "normalized | full")
tfidf("text", str_, ste, "raw | subset"); tfidf("norm", str_, ste, "normalized | subset")

def embed(mid, texts, bs, maxlen, prefix_pool="mean"):
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(mid, torch_dtype=torch.float32).eval()
    order = np.argsort([len(t) for t in texts]); out = [None] * len(texts)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            ids = order[i:i + bs]
            enc = tok([texts[j] for j in ids], return_tensors="pt", padding=True, truncation=True, max_length=maxlen)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = ((h * m).sum(1) / m.sum(1)).numpy()
            for k, j in enumerate(ids): out[j] = e[k]
            if (i // bs) % 40 == 0: print(mid.split("/")[-1], i, "/", len(texts), round(time.time() - t0), "s", flush=True)
    del model
    return np.vstack(out), time.time() - t0

def mlp_fit(Xtr, ytr, Xva, yva, Xte, ep=40):
    sc = StandardScaler().fit(Xtr)
    a, b, c = [torch.tensor(sc.transform(x), dtype=torch.float32) for x in (Xtr, Xva, Xte)]
    yt = torch.tensor(ytr.values)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(a.shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3))
    w = torch.tensor(len(ytr) / (3 * np.bincount(ytr.values, minlength=3)), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); lossf = nn.CrossEntropyLoss(weight=w)
    best, bs_ = -1, None
    for e in range(ep):
        net.train(); perm = torch.randperm(len(a))
        for i in range(0, len(a), 128):
            j = perm[i:i + 128]; opt.zero_grad(); lossf(net(a[j]), yt[j]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            f = f1_score(yva, net(b).argmax(1).numpy(), average="macro")
            if f > best: best, bs_ = f, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(bs_); net.eval()
    with torch.no_grad(): return net(c).argmax(1).numpy()

def heads(name, E, a, v, b, tag, secs):
    Xtr, Xva, Xte = E[a], E[v], E[b]
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced").fit(sc.transform(Xtr), df.y[a])
    add(name + " + LogReg", tag, df.y[b], lr.predict(sc.transform(Xte)), secs)
    add(name + " + MLP head", tag, df.y[b], mlp_fit(Xtr, df.y[a], Xva, df.y[v], Xte), secs)

MINI = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
for col in ("text", "norm"):
    E, s = embed(MINI, df[col].tolist(), 64, 64)
    heads("MiniLM-L12 frozen", E, tr, va, te, col.replace("text", "raw").replace("norm", "normalized") + " | full", s)
    ES = E  # subset rows reuse the same embeddings
    heads("MiniLM-L12 frozen", ES, str_, sva, ste, col.replace("text", "raw").replace("norm", "normalized") + " | subset", s)
    pd.DataFrame(R).to_csv("results.csv", index=False)

QW = "Qwen/Qwen2.5-0.5B"
txt = df.text[sub].tolist()
EQ, s = embed(QW, txt, 32, 96)
Efull = np.zeros((len(df), EQ.shape[1]), dtype=np.float32); Efull[sub] = EQ
heads("Qwen2.5-0.5B frozen", Efull, str_, sva, ste, "raw | subset", s)

out = pd.DataFrame(R); out.to_csv("results.csv", index=False)
print("\n===== RESULTS =====")
print(out.drop(columns=["note"]).to_string(index=False))
print("REFERENCE (README, full test 4,024): DistilBERT fine-tuned macro-F1 0.653, TF-IDF+LR 0.649")
