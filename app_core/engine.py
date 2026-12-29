"""Loading the model bundle and running predictions, explanations, tone and similar-review search."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import knowledge

APP_ROOT = Path(__file__).resolve().parents[1]


def _secret(name, default=None):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:                      # no secrets file (local run)
        return os.environ.get(name, default)


@st.cache_resource(show_spinner="Downloading the trained models (first start only)…")
def bundle_dir() -> str:
    """Local ./bundle folder if present, otherwise download the Hugging Face repo named in the BUNDLE_REPO secret."""
    for cand in [_secret("BUNDLE_DIR"), APP_ROOT / "bundle"]:
        if cand and (Path(cand) / "manifest.json").exists():
            return str(cand)
    repo = _secret("BUNDLE_REPO")
    if not repo:
        st.error("No models found. Put the bundle in a `bundle/` folder next to the app, or set the "
                 "`BUNDLE_REPO` secret to your Hugging Face repository (see README).")
        st.stop()
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, token=_secret("HF_TOKEN"))


@st.cache_resource(show_spinner=False)
def manifest() -> dict:
    root = Path(bundle_dir())
    m = json.load(open(root / "manifest.json"))
    only = [k.strip() for k in str(_secret("APP_MODELS", "")).split(",") if k.strip() in m["models"]]
    if only:                               # optional secret to load fewer models, e.g. APP_MODELS = "roberta-base,distilbert"
        m["models"] = only
        m["default_model"] = m["default_model"] if m["default_model"] in only else only[0]
        m["best_model"] = m["best_model"] if m["best_model"] in only else only[0]
    m["model_meta"] = {k: json.load(open(root / "models" / k / "meta.json")) for k in m["models"]}
    knowledge.load_definitions(str(root / "data" / "label_definitions.csv"))
    return m


def bundle_file(*parts) -> Path:
    return Path(bundle_dir()).joinpath(*parts)


class OnnxClassifier:
    """Runs an exported model with onnxruntime + tokenizers only (no PyTorch). Same code as the export notebook."""

    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.meta = json.load(open(os.path.join(folder, "meta.json")))
        self.labels = self.meta["labels"]
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.meta["max_len"])
        self.tok.enable_padding(pad_id=self.meta["pad_id"], pad_token=self.meta["pad_token"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.enable_cpu_mem_arena = False
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(os.path.join(folder, "model.onnx"), so, providers=["CPUExecutionProvider"])

    def predict_proba(self, texts, batch_size=16):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch([str(t) for t in texts[i:i + batch_size]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0].astype(np.float64)
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            out.append(p / p.sum(1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)))


@st.cache_resource(show_spinner="Loading the model…")
def get_model(key: str) -> OnnxClassifier:
    return OnnxClassifier(str(bundle_file("models", key)))


@st.cache_data(show_spinner=False)
def reviews() -> pd.DataFrame:
    p = bundle_file("data", "reviews.csv.gz")
    if not p.exists():
        return pd.DataFrame(columns=["text", "label_name", "split", "app", "category"])
    d = pd.read_csv(p)
    d["text"] = d["text"].fillna("").astype(str)
    if "platform" not in d.columns:             # older bundles: add the platform from the lookup shipped with the app
        lookup = APP_ROOT / "data" / "review_platform.csv.gz"
        if lookup.exists():
            import hashlib
            m = pd.read_csv(lookup).drop_duplicates("key").set_index("key")["platform"]
            d["platform"] = d["text"].str.strip().map(lambda t: hashlib.md5(t.encode()).hexdigest()[:12]).map(m)
    else:
        d["platform"] = d["platform"].replace({"google_play": "Google Play", "app_store": "App Store"})
    return d


@st.cache_data(show_spinner=False)
def result_table(name: str):
    p = bundle_file("results", name)
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0) if name == "confusion_matrix.csv" else pd.read_csv(p)


@st.cache_resource(show_spinner="Indexing the labelled reviews…")
def similarity_index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    d = reviews()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    return vec, vec.fit_transform(d["text"])


def similar_reviews(text: str, k: int = 5) -> pd.DataFrame:
    d = reviews()
    if d.empty:
        return d
    vec, X = similarity_index()
    sims = (X @ vec.transform([text]).T).toarray().ravel()
    top = np.argsort(-sims)[:k]
    out = d.iloc[top].copy()
    out["similarity"] = sims[top]
    return out[out["similarity"] > 0.05]


@st.cache_resource(show_spinner="Training the classical TF-IDF model (first use only)…")
def classical_model():
    """TF-IDF + logistic regression, trained in the app on the training split so no pickle files are needed."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    d = reviews()
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    labels = manifest()["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=3, max_iter=2000, class_weight="balanced"))
    pipe.fit(tr["text"], tr["label_name"].map(l2i))
    f1 = f1_score(te["label_name"].map(l2i), pipe.predict(te["text"]), average="macro") if len(te) else float("nan")
    return pipe, f1


def classical_proba(texts):
    pipe, _ = classical_model()
    p = np.zeros((len(texts), len(manifest()["labels"])))
    p[:, pipe.classes_] = pipe.predict_proba(texts)
    return p


@st.cache_resource(show_spinner=False)
def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def tone(text: str) -> tuple:
    """Heuristic tone of the review (VADER lexicon): decides whether advice is framed as a fix or a strength."""
    c = _vader().polarity_scores(text)["compound"]
    if c >= 0.35:
        return "positive", c
    if c <= -0.15:
        return "negative", c
    return "mixed", c


def explain(model: OnnxClassifier, text: str, label_idx: int, max_words: int = 60):
    """Word importance by occlusion: how much the predicted label's probability drops when each word is removed."""
    tokens = re.findall(r"\S+|\s+", text)
    word_pos = [i for i, t in enumerate(tokens) if not t.isspace()]
    if not word_pos or len(word_pos) > max_words:
        return None
    base = model.predict_proba([text])[0, label_idx]
    variants = ["".join(t for j, t in enumerate(tokens) if j != i) for i in word_pos]
    drops = base - model.predict_proba(variants)[:, label_idx]
    scores = np.zeros(len(tokens))
    scores[word_pos] = drops
    return tokens, scores


def sample_reviews() -> dict:
    return {
        "Confusing UI": "The new update made everything so confusing. I can't figure out how to do anything anymore, too many options on one screen.",
        "Hidden setting": "Where is the option to turn off notifications? I searched every menu and still can't find it.",
        "Deleted by mistake": "I accidentally deleted my whole playlist with one tap and there is no undo. Please add a confirmation!",
        "Small text": "Font is way too small and there's no way to increase it. My father can't read anything on this app.",
        "Lovely design": "Beautiful clean design and the dark mode looks amazing. Really pleasant to use every day.",
        "Crashes": "App crashes every time I open it after the latest update. Fix it please.",
    }
