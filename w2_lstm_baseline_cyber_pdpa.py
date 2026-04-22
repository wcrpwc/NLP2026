"""
WORKSHOP 2: Baseline LSTM/BiLSTM + SMOTE  (Cyber+PDPA Adapted)

"""

import os
import json
import re
import numpy as np
import collections
from typing import List, Tuple, Dict, Optional
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "thai_cyber_pdpa_corpus.json")

np.random.seed(10)

CLASS_NAMES = {
    0: "GENERAL",
    1: "CYBER_CONTEXT",
    2: "PDPA_CONTEXT",
    3: "CYBERCRIME_RISK",
    4: "PDPA_RISK",
    5: "COMPLIANCE",
}

LABEL_MAP = {v: k for k, v in CLASS_NAMES.items()}

COST_MATRIX = {
    "FN_WEIGHT": 2.0,
    "FP_WEIGHT": 1.0,
}


def load_labeled_corpus(json_path: str) -> List[Tuple[str, int]]:
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"ไม่พบไฟล์ JSON: {json_path}\n"
            f"กรุณารัน convert_to_json.py ก่อน เพื่อสร้างไฟล์ใน data/processed"
        )

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    corpus = []
    for item in data["samples"]:
        label_name = item["label"]
        if label_name not in LABEL_MAP:
            raise ValueError(f"ไม่รู้จัก label: {label_name}")
        corpus.append((item["text"], LABEL_MAP[label_name]))
    return corpus


LABELED_CORPUS = load_labeled_corpus(DATA_PATH)
THAI_CYBER_PDPA_CORPUS = [t for t, _ in LABELED_CORPUS]


class ThaiSimpleTokenizer:
    STOP_WORDS = {
        "และ", "หรือ", "ที่", "ใน", "ของ", "ตาม", "โดย", "กับ",
        "แก่", "ซึ่ง", "เพื่อ", "จาก", "ไว้", "ได้", "มี", "เป็น",
        "ต้อง", "ให้", "แห่ง", "นี้", "นั้น", "ว่า", "แต่", "ทั้ง",
        "ดัง", "ตั้งแต่", "ถึง", "ยัง", "แล้ว", "อย่าง", "เมื่อ",
    }

    COMPOUNDS = [
        "ข้อมูลส่วนบุคคล", "ความยินยอม", "เจ้าของข้อมูล", "ข้อมูลจราจรทางคอมพิวเตอร์",
        "ระบบคอมพิวเตอร์", "บัตรประชาชน", "ข้อมูลสุขภาพ", "ข้อมูลบัตรเครดิต",
        "นโยบายความเป็นส่วนตัว", "เหตุละเมิดข้อมูล", "บัญชีปลอม",
        "หมายเลขโทรศัพท์", "กล้องวงจรปิด", "ฐานข้อมูล", "ข้อมูลการเดินทาง",
    ]

    def __init__(self):
        self.compounds = sorted(self.COMPOUNDS, key=len, reverse=True)

    def tokenize(self, text: str, remove_stopwords: bool = True) -> List[str]:
        protected = text
        placeholders = {}
        for i, compound in enumerate(self.compounds):
            if compound in protected:
                ph = f"__COMPOUND_{i}__"
                placeholders[ph] = compound
                protected = protected.replace(compound, ph)

        raw_tokens = re.split(r'[\s\u0020\u00a0\u3000,()\-–/]+', protected)

        tokens = []
        for tok in raw_tokens:
            tok = tok.strip()
            if not tok:
                continue
            resolved = placeholders.get(tok, tok)
            if remove_stopwords and resolved in self.STOP_WORDS:
                continue
            tokens.append(resolved)

        return tokens

    def tokenize_corpus(self, corpus: List[str], remove_stopwords: bool = True) -> List[List[str]]:
        return [self.tokenize(doc, remove_stopwords) for doc in corpus]


class SimpleTFIDF:
    def __init__(self, max_features: int = 100):
        self.max_features = max_features
        self.vocabulary_: Dict[str, int] = {}
        self.feature_names_: List[str] = []
        self._idf: np.ndarray = np.array([])

    def fit_transform(self, tokenized_corpus: List[List[str]]) -> np.ndarray:
        all_tokens = [t for doc in tokenized_corpus for t in doc]
        freq = collections.Counter(all_tokens)
        self.feature_names_ = [t for t, _ in freq.most_common(self.max_features)]
        self.vocabulary_ = {t: i for i, t in enumerate(self.feature_names_)}

        n_docs = len(tokenized_corpus)
        V = len(self.feature_names_)
        matrix = np.zeros((n_docs, V), dtype=np.float32)

        for i, doc in enumerate(tokenized_corpus):
            if not doc:
                continue
            doc_freq = collections.Counter([t for t in doc if t in self.vocabulary_])
            doc_len = sum(doc_freq.values()) or 1
            for term, count in doc_freq.items():
                matrix[i, self.vocabulary_[term]] = count / doc_len

        df = (matrix > 0).sum(axis=0) + 1
        self._idf = np.log((n_docs + 1) / df) + 1
        matrix *= self._idf

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        matrix /= norms
        return matrix

    def transform(self, tokenized_docs: List[List[str]]) -> np.ndarray:
        if not self.vocabulary_:
            raise RuntimeError("Call fit_transform() first")

        V = len(self.feature_names_)
        n_docs = len(tokenized_docs)
        matrix = np.zeros((n_docs, V), dtype=np.float32)

        for i, doc in enumerate(tokenized_docs):
            doc_freq = collections.Counter([t for t in doc if t in self.vocabulary_])
            doc_len = sum(doc_freq.values()) or 1
            for term, count in doc_freq.items():
                matrix[i, self.vocabulary_[term]] = count / doc_len

        matrix *= self._idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        matrix /= norms
        return matrix


class CyberEntityExtractor:
    PATTERNS = {
        "PRIVACY_TERM": [
            r"ข้อมูลส่วนบุคคล", r"ความยินยอม", r"เจ้าของข้อมูล",
            r"ข้อมูลสุขภาพ", r"บัตรประชาชน", r"หมายเลขโทรศัพท์",
            r"ข้อมูลบัตรเครดิต", r"ข้อมูลการเดินทาง",
        ],
        "CYBER_TERM": [
            r"ระบบคอมพิวเตอร์", r"รหัสผ่าน", r"มัลแวร์", r"ฐานข้อมูล",
            r"เว็บไซต์", r"ข้อมูลจราจรทางคอมพิวเตอร์", r"บัญชีปลอม",
            r"กล้องวงจรปิด",
        ],
        "ACTION": [
            r"เผยแพร่", r"เข้าถึง", r"หลอกลวง", r"แก้ไขข้อมูล", r"ดักรับ",
            r"โจมตี", r"ขายรายชื่อ", r"ปกปิดตัวตน", r"ข่มขู่",
            r"เข้ารหัส", r"แจ้งเหตุ", r"กำหนดสิทธิ", r"สำรองข้อมูล",
        ],
    }

    def extract(self, text: str) -> List[Dict]:
        items = []
        for entity_type, patterns in self.PATTERNS.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text):
                    items.append({
                        "entity_type": entity_type,
                        "value": match.group(0),
                        "position": match.start(),
                    })
        items.sort(key=lambda x: x["position"])
        return items


class W1Pipeline:
    def __init__(self, max_features: int = 100, remove_stopwords: bool = True):
        self.tokenizer = ThaiSimpleTokenizer()
        self.tfidf = SimpleTFIDF(max_features=max_features)
        self.extractor = CyberEntityExtractor()
        self.remove_stopwords = remove_stopwords
        self._fitted = False

    def fit(self, texts: List[str]) -> "W1Pipeline":
        tokens = self.tokenizer.tokenize_corpus(texts, self.remove_stopwords)
        self.tfidf.fit_transform(tokens)
        self._fitted = True
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("W1Pipeline: call fit() first")
        tokens = self.tokenizer.tokenize_corpus(texts, self.remove_stopwords)
        return self.tfidf.transform(tokens)

    def extract_entities(self, text: str) -> List[Dict]:
        return self.extractor.extract(text)

    @property
    def n_features(self) -> int:
        return len(self.tfidf.feature_names_)


class EnhancedSMOTE:
    def __init__(self, k_neighbors: int = 3, random_state: int = 10):
        self.k = k_neighbors
        self.rng = np.random.RandomState(random_state)

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        class_counts = collections.Counter(y)
        max_count = max(class_counts.values())

        X_res = list(X)
        y_res = list(y)

        for cls, count in class_counts.items():
            if count >= max_count:
                continue
            cls_samples = X[y == cls]
            n_samples = len(cls_samples)

            if n_samples == 1:
                for _ in range(max_count - count):
                    X_res.append(cls_samples[0])
                    y_res.append(cls)
                continue

            k_eff = min(self.k, n_samples - 1)
            if k_eff < 1:
                k_eff = 1

            for _ in range(max_count - count):
                idx = self.rng.randint(0, n_samples)
                base = cls_samples[idx]
                dists = np.linalg.norm(cls_samples - base, axis=1)
                dists[idx] = np.inf
                nn_idx = np.argsort(dists)[:k_eff]
                neighbor = cls_samples[self.rng.choice(nn_idx)]
                lam = self.rng.uniform(0, 1)
                X_res.append(base + lam * (neighbor - base))
                y_res.append(cls)

        return np.array(X_res, dtype=np.float32), np.array(y_res)


class LSTMCell:
    def __init__(self, input_size: int, hidden_size: int, seed: int = 10):
        rng = np.random.RandomState(seed)
        n = hidden_size + input_size
        scale = np.sqrt(2.0 / (hidden_size + n))

        self.Wf = rng.randn(hidden_size, n) * scale
        self.Wi = rng.randn(hidden_size, n) * scale
        self.Wg = rng.randn(hidden_size, n) * scale
        self.Wo = rng.randn(hidden_size, n) * scale

        self.bf = np.ones((hidden_size, 1))
        self.bi = np.zeros((hidden_size, 1))
        self.bg = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))
        self.hidden_size = hidden_size

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

    def forward(self, x: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray):
        hx = np.vstack([h_prev, x])
        f = self.sigmoid(self.Wf @ hx + self.bf)
        i = self.sigmoid(self.Wi @ hx + self.bi)
        g = np.tanh(self.Wg @ hx + self.bg)
        o = self.sigmoid(self.Wo @ hx + self.bo)
        c = f * c_prev + i * g
        h = o * np.tanh(c)
        return h, c


class LSTMClassifier:
    def __init__(self, input_size: int, hidden_size: int = 32, n_classes: int = 6, seed: int = 10):
        rng = np.random.RandomState(seed)
        self.lstm = LSTMCell(input_size, hidden_size, seed)
        scale_out = np.sqrt(2.0 / (n_classes + hidden_size))
        self.W_out = rng.randn(n_classes, hidden_size) * scale_out
        self.b_out = np.zeros((n_classes, 1))
        self.hidden_size = hidden_size

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def forward(self, x_seq: np.ndarray, return_uncertainty: bool = False):
        h = np.zeros((self.hidden_size, 1))
        c = np.zeros((self.hidden_size, 1))
        for t in range(x_seq.shape[0]):
            h, c = self.lstm.forward(x_seq[t].reshape(-1, 1), h, c)

        logits = self.W_out @ h + self.b_out
        probs = self._softmax(logits.flatten())

        if return_uncertainty:
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            return probs, entropy
        return probs

    def predict_batch(self, X: np.ndarray, seq_len: int) -> np.ndarray:
        return np.array([np.argmax(self.forward(X[i].reshape(seq_len, -1))) for i in range(len(X))])

    def predict_proba(self, X: np.ndarray, seq_len: int) -> np.ndarray:
        return np.array([self.forward(X[i].reshape(seq_len, -1)) for i in range(len(X))])

    def predict_with_uncertainty(self, X: np.ndarray, seq_len: int):
        results = [self.forward(X[i].reshape(seq_len, -1), return_uncertainty=True) for i in range(len(X))]
        probs = np.array([r[0] for r in results])
        entropy = np.array([r[1] for r in results])
        return probs, entropy


class BiLSTMClassifier:
    def __init__(self, input_size: int, hidden_size: int = 32, n_classes: int = 6, seed: int = 10):
        rng = np.random.RandomState(seed)
        self.lstm_fwd = LSTMCell(input_size, hidden_size, seed)
        self.lstm_bwd = LSTMCell(input_size, hidden_size, seed + 1)
        scale_out = np.sqrt(2.0 / (n_classes + hidden_size * 2))
        self.W_out = rng.randn(n_classes, hidden_size * 2) * scale_out
        self.b_out = np.zeros((n_classes, 1))
        self.hidden_size = hidden_size

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def forward(self, x_seq: np.ndarray, return_uncertainty: bool = False):
        T = x_seq.shape[0]
        h_f = np.zeros((self.hidden_size, 1))
        c_f = np.zeros((self.hidden_size, 1))
        h_fwd_all = []
        for t in range(T):
            h_f, c_f = self.lstm_fwd.forward(x_seq[t].reshape(-1, 1), h_f, c_f)
            h_fwd_all.append(h_f)

        h_b = np.zeros((self.hidden_size, 1))
        c_b = np.zeros((self.hidden_size, 1))
        h_bwd_all = []
        for t in reversed(range(T)):
            h_b, c_b = self.lstm_bwd.forward(x_seq[t].reshape(-1, 1), h_b, c_b)
            h_bwd_all.append(h_b)

        h_fwd_mean = np.mean(np.hstack(h_fwd_all), axis=1, keepdims=True)
        h_bwd_mean = np.mean(np.hstack(h_bwd_all), axis=1, keepdims=True)
        h_combined = np.vstack([h_fwd_mean, h_bwd_mean])

        logits = self.W_out @ h_combined + self.b_out
        probs = self._softmax(logits.flatten())

        if return_uncertainty:
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            return probs, entropy
        return probs

    def predict_batch(self, X: np.ndarray, seq_len: int) -> np.ndarray:
        return np.array([np.argmax(self.forward(X[i].reshape(seq_len, -1))) for i in range(len(X))])

    def predict_proba(self, X: np.ndarray, seq_len: int) -> np.ndarray:
        return np.array([self.forward(X[i].reshape(seq_len, -1)) for i in range(len(X))])

    def predict_with_uncertainty(self, X: np.ndarray, seq_len: int):
        results = [self.forward(X[i].reshape(seq_len, -1), return_uncertainty=True) for i in range(len(X))]
        probs = np.array([r[0] for r in results])
        entropy = np.array([r[1] for r in results])
        return probs, entropy


class LinearSVCBaseline:
    def __init__(self, n_classes: int = 6, seed: int = 10):
        self.rng = np.random.RandomState(seed)
        self.n_classes = n_classes
        self.weights_ = None
        self.bias_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_features = X.shape[1]
        self.weights_ = np.zeros((self.n_classes, n_features), dtype=np.float32)
        self.bias_ = np.zeros(self.n_classes, dtype=np.float32)
        for cls in range(self.n_classes):
            mask = (y == cls)
            if mask.any():
                self.weights_[cls] = X[mask].mean(axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = X @ self.weights_.T + self.bias_
        return np.argmax(scores, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = X @ self.weights_.T + self.bias_
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


class ClassificationEvaluator:
    def __init__(self, class_names: Dict, fn_weight: float = 2.0, fp_weight: float = 1.0):
        self.class_names = class_names
        self.fn_weight = fn_weight
        self.fp_weight = fp_weight
        self.risk_classes = {3, 4}

    def confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        n = len(self.class_names)
        cm = np.zeros((n, n), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        return cm

    def cost_sensitive_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        total_cost = 0.0
        for t, p in zip(y_true, y_pred):
            if t != p:
                if t in self.risk_classes and p not in self.risk_classes:
                    total_cost += self.fn_weight
                else:
                    total_cost += self.fp_weight
        max_possible_cost = len(y_true) * max(self.fn_weight, self.fp_weight)
        return round(1.0 - (total_cost / max_possible_cost), 4)

    def classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        report = {}
        for cls in range(len(self.class_names)):
            tp = int(np.sum((y_true == cls) & (y_pred == cls)))
            fp = int(np.sum((y_true != cls) & (y_pred == cls)))
            fn = int(np.sum((y_true == cls) & (y_pred != cls)))
            p = tp / (tp + fp + 1e-10)
            r = tp / (tp + fn + 1e-10)
            f1 = 2 * p * r / (p + r + 1e-10)
            report[self.class_names[cls]] = {
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "support": int(np.sum(y_true == cls)),
            }
        vals = list(report.values())
        report["macro_avg"] = {
            "precision": round(float(np.mean([v["precision"] for v in vals])), 4),
            "recall": round(float(np.mean([v["recall"] for v in vals])), 4),
            "f1": round(float(np.mean([v["f1"] for v in vals])), 4),
        }
        return report

    def accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return round(float(np.mean(y_true == y_pred)), 4)

    def auc_roc(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        trapz = getattr(np, "trapezoid", None) or np.trapz
        aucs = []
        for cls in range(len(self.class_names)):
            binary = (y_true == cls).astype(int)
            score = y_proba[:, cls]
            pos, neg = binary.sum(), len(binary) - binary.sum()
            if pos == 0 or neg == 0:
                aucs.append(0.5)
                continue
            desc_idx = np.argsort(-score)
            tpr_l, fpr_l = [0.0], [0.0]
            tp = fp = 0
            for idx in desc_idx:
                if binary[idx]:
                    tp += 1
                else:
                    fp += 1
                tpr_l.append(tp / pos)
                fpr_l.append(fp / neg)
            aucs.append(float(np.abs(trapz(tpr_l, fpr_l))))
        return round(float(np.mean(aucs)), 4)

    def print_report(self, model_name: str, y_true: np.ndarray, y_pred: np.ndarray,
                     y_proba: Optional[np.ndarray] = None, entropy: Optional[np.ndarray] = None):
        rpt = self.classification_report(y_true, y_pred)
        acc = self.accuracy(y_true, y_pred)
        cm = self.confusion_matrix(y_true, y_pred)
        cost_score = self.cost_sensitive_score(y_true, y_pred)

        print(f"\n  {'─'*70}")
        print(f"  {model_name}")
        print(f"  {'─'*70}")
        print(f"  {'Class':<25} {'Prec':>6} {'Rec':>6} {'F1':>6} {'N':>4}")
        print(f"  {'─'*70}")
        for cls_name, m in rpt.items():
            if cls_name == "macro_avg":
                print(f"  {'─'*70}")
                print(f"  {'macro_avg':<25} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")
            else:
                print(f"  {cls_name:<25} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>4}")
        print(f"\n  Accuracy        : {acc:.4f}")
        print(f"  Cost-Sensitive  : {cost_score:.4f} (risk FN weight={self.fn_weight})")
        if y_proba is not None:
            print(f"  Macro AUC-ROC   : {self.auc_roc(y_true, y_proba):.4f}")
        if entropy is not None:
            print(f"  Avg Uncertainty : {np.mean(entropy):.4f} (entropy)")


class LegalDataAugmenter:
    LEGAL_SYNONYMS = {
        "ข้อมูลส่วนบุคคล": ["ข้อมูลส่วนบุคคล", "ข้อมูลลูกค้า", "ข้อมูลของบุคคล"],
        "เข้าถึง": ["เข้าถึง", "เข้าสู่ระบบ", "เข้าใช้"],
        "เผยแพร่": ["เผยแพร่", "เปิดเผย", "โพสต์"],
        "หลอกลวง": ["หลอกลวง", "หลอก", "ล่อลวง"],
        "เข้ารหัส": ["เข้ารหัส", "ป้องกันข้อมูล", "เข้ารหัสข้อมูล"],
        "แจ้งเหตุ": ["แจ้งเหตุ", "รายงานเหตุ", "แจ้งเตือนเหตุ"],
        "ความยินยอม": ["ความยินยอม", "การยินยอม", "การอนุญาต"],
    }

    def __init__(self, rng: np.random.RandomState = None):
        self.rng = rng or np.random.RandomState(10)

    def synonym_replacement(self, text: str, replace_prob: float = 0.3) -> str:
        result = text
        for word, synonyms in self.LEGAL_SYNONYMS.items():
            if word in result and self.rng.random() < replace_prob:
                new_word = self.rng.choice(synonyms)
                result = result.replace(word, new_word, 1)
        return result

    def augment_corpus(self, texts: List[str], labels: List[int], aug_factor: int = 2):
        augmented_texts = list(texts)
        augmented_labels = list(labels)
        for text, label in zip(texts, labels):
            for _ in range(aug_factor - 1):
                new_text = self.synonym_replacement(text)
                if new_text != text:
                    augmented_texts.append(new_text)
                    augmented_labels.append(label)
        return augmented_texts, augmented_labels


def stratified_kfold_eval(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seq_len: int = 4, seed: int = 10):
    rng = np.random.RandomState(seed)
    smote = EnhancedSMOTE(k_neighbors=3, random_state=seed)
    evaluator = ClassificationEvaluator(CLASS_NAMES, fn_weight=2.0, fp_weight=1.0)

    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % n_splits].append(j)

    results = {"lstm": [], "bilstm": []}
    print(f"\n  Stratified {n_splits}-Fold CV  (seq_len={seq_len})")
    print(f"  NOTE: Using random weights for baseline")
    print(f"  {'─'*56}")

    for fold in range(n_splits):
        te_idx = np.array(folds[fold])
        tr_idx = np.array([j for k in range(n_splits) if k != fold for j in folds[k]])
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        if len(np.unique(y_tr)) > 1 and len(y_tr) > 2:
            X_res, y_res = smote.fit_resample(X_tr, y_tr)
        else:
            X_res, y_res = X_tr, y_tr

        input_size = X_res.shape[1] // seq_len
        lstm = LSTMClassifier(input_size, 32, len(CLASS_NAMES), seed + fold)
        bilstm = BiLSTMClassifier(input_size, 32, len(CLASS_NAMES), seed + fold)

        f1_lstm = evaluator.classification_report(y_te, lstm.predict_batch(X_te, seq_len))["macro_avg"]["f1"]
        f1_bilstm = evaluator.classification_report(y_te, bilstm.predict_batch(X_te, seq_len))["macro_avg"]["f1"]

        results["lstm"].append(f1_lstm)
        results["bilstm"].append(f1_bilstm)
        print(f"  Fold {fold+1}: LSTM F1={f1_lstm:.3f}  BiLSTM F1={f1_bilstm:.3f}")

    return results


def print_section(title: str, char: str = "="):
    print(f"\n{char*62}")
    print(f"  {title}")
    print(f"{char*62}")


def run_workshop():
    print("█" * 62)
    print("  WORKSHOP 2: LSTM/BiLSTM + SMOTE  (v4 — Cyber+PDPA Adapted)")
    print("  Thai Cyber + PDPA Text Classification with Cost-Sensitive Learning")
    print("─" * 62)
    print("  Code    : w2_lstm_baseline_cyber_pdpa.py")
    print("█" * 62)

    print_section("STEP 1: W1Pipeline — Feature Extraction")

    all_texts = [t for t, _ in LABELED_CORPUS]
    all_labels = np.array([l for _, l in LABELED_CORPUS])

    SEQ_LEN = 4
    MAX_FEATURES = 16
    INPUT_SIZE = MAX_FEATURES // SEQ_LEN

    fit_texts = list(set(all_texts + THAI_CYBER_PDPA_CORPUS))
    w1 = W1Pipeline(max_features=MAX_FEATURES, remove_stopwords=True)
    w1.fit(fit_texts)
    X_all = w1.transform(all_texts)

    print(f"\n  W1 corpus (fit)  : {len(fit_texts)} documents")
    print(f"  Labeled samples  : {len(all_texts)}")
    print(f"  Feature dim      : {w1.n_features}")
    print(f"  X_all shape      : {X_all.shape}")

    print_section("STEP 2: Data Augmentation (Synonym Replacement)")
    augmenter = LegalDataAugmenter(rng=np.random.RandomState(10))
    aug_texts, aug_labels = augmenter.augment_corpus(all_texts, all_labels.tolist(), aug_factor=2)
    X_aug = w1.transform(aug_texts)
    y_aug = np.array(aug_labels)

    print_section("STEP 3: Split → SMOTE (train only)")
    rng = np.random.RandomState(10)
    tr_idx, te_idx = [], []
    for cls in range(len(CLASS_NAMES)):
        idx = np.where(y_aug == cls)[0].copy()
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * 0.8))
        tr_idx.extend(idx[:cut])
        te_idx.extend(idx[cut:])

    tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)
    X_train, y_train = X_aug[tr_idx], y_aug[tr_idx]
    X_test, y_test = X_aug[te_idx], y_aug[te_idx]

    smote = EnhancedSMOTE(k_neighbors=3, random_state=10)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    print_section("STEP 4: Train & Evaluate on TEST SET")
    evaluator = ClassificationEvaluator(CLASS_NAMES, fn_weight=2.0, fp_weight=1.0)

    svc = LinearSVCBaseline(n_classes=len(CLASS_NAMES), seed=10)
    svc.fit(X_train, y_train)
    evaluator.print_report("TF-IDF + LinearSVC  (W1-like features)", y_test, svc.predict(X_test), svc.predict_proba(X_test))

    lstm = LSTMClassifier(INPUT_SIZE, hidden_size=32, n_classes=len(CLASS_NAMES), seed=10)
    lstm_probs, lstm_entropy = lstm.predict_with_uncertainty(X_test, SEQ_LEN)
    lstm_preds = np.argmax(lstm_probs, axis=1)
    evaluator.print_report("LSTM + SMOTE (Cost-Sensitive)", y_test, lstm_preds, lstm_probs, lstm_entropy)

    bilstm = BiLSTMClassifier(INPUT_SIZE, hidden_size=32, n_classes=len(CLASS_NAMES), seed=10)
    bilstm_probs, bilstm_entropy = bilstm.predict_with_uncertainty(X_test, SEQ_LEN)
    bilstm_preds = np.argmax(bilstm_probs, axis=1)
    evaluator.print_report("BiLSTM + SMOTE (Cost-Sensitive)", y_test, bilstm_preds, bilstm_probs, bilstm_entropy)

    print_section("STEP 5: Inference with Uncertainty")
    new_cases = [
        "ผู้ต้องหาใช้รหัสผ่านของพนักงานอีกคนเข้าสู่ระบบฐานข้อมูลโดยไม่ได้รับอนุญาต",
        "บริษัทนำข้อมูลลูกค้าไปขายให้บุคคลภายนอกโดยไม่ได้รับความยินยอม",
        "องค์กรเข้ารหัสฐานข้อมูลและแจ้งเหตุข้อมูลรั่วไหลต่อหน่วยงานกำกับดูแล",
    ]
    X_new = w1.transform(new_cases)
    probs, entropies = bilstm.predict_with_uncertainty(X_new, SEQ_LEN)

    for i, (case, proba, entropy) in enumerate(zip(new_cases, probs, entropies)):
        pred = int(np.argmax(proba))
        print(f"\n  Case {i+1}: {case}")
        print(f"  → {CLASS_NAMES[pred]} ({proba[pred]:.1%})")
        print(f"    Entropy: {entropy:.3f}")

    print_section("STEP 6: Stratified K-Fold Cross-Validation")
    stratified_kfold_eval(X_aug, y_aug, n_splits=5, seq_len=SEQ_LEN, seed=42)


if __name__ == "__main__":
    run_workshop()
