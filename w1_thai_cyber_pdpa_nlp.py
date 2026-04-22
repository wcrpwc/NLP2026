import os
import re
import json
import math
from collections import Counter, defaultdict
from typing import List, Dict, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "thai_cyber_pdpa_corpus.json")

def load_dataset(path: str) -> Tuple[List[str], List[Dict]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data["samples"]
    texts = [s["text"] for s in samples]
    return texts, samples

class ThaiSimpleTokenizer:
    STOPWORDS = {
        "ของ","ที่","และ","ใน","โดย","ให้","ได้","มี","เป็น","ไป","จาก","กับ",
        "อย่าง","ตาม","หรือ","ไว้","ต่อ","แก่","ยัง","เมื่อ","ก่อน","แล้ว"
    }

    COMPOUNDS = [
        "ข้อมูลส่วนบุคคล","ความยินยอม","เจ้าของข้อมูล","ข้อมูลจราจรทางคอมพิวเตอร์",
        "ระบบคอมพิวเตอร์","บัตรประชาชน","ข้อมูลสุขภาพ","ข้อมูลบัตรเครดิต",
        "นโยบายความเป็นส่วนตัว","เหตุละเมิดข้อมูล","บัญชีปลอม"
    ]

    def tokenize(self, text: str, remove_stopwords: bool = True) -> List[str]:
        protected = text
        ph_map = {}
        for i, c in enumerate(sorted(self.COMPOUNDS, key=len, reverse=True)):
            if c in protected:
                ph = f"__P{i}__"
                ph_map[ph] = c
                protected = protected.replace(c, f" {ph} ")
        rough = re.split(r"[\s,()\-–/]+", protected)
        tokens = []
        for tok in rough:
            tok = tok.strip()
            if not tok:
                continue
            tok = ph_map.get(tok, tok)
            if remove_stopwords and tok in self.STOPWORDS:
                continue
            tokens.append(tok)
        return tokens

    def tokenize_corpus(self, texts: List[str]) -> List[List[str]]:
        return [self.tokenize(t) for t in texts]

class SimpleTFIDF:
    def __init__(self, max_features: int = 80):
        self.max_features = max_features
        self.vocab: Dict[str, int] = {}
        self.features: List[str] = []
        self.idf: List[float] = []

    def fit_transform(self, docs: List[List[str]]) -> List[List[float]]:
        freq = Counter(tok for doc in docs for tok in doc)
        self.features = [w for w, _ in freq.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(self.features)}

        n_docs = len(docs)
        df = [0] * len(self.features)
        tf = [[0.0] * len(self.features) for _ in range(n_docs)]

        for i, doc in enumerate(docs):
            counts = Counter(t for t in doc if t in self.vocab)
            doc_len = sum(counts.values()) or 1
            seen = set()
            for t, c in counts.items():
                idx = self.vocab[t]
                tf[i][idx] = c / doc_len
                if t not in seen:
                    df[idx] += 1
                    seen.add(t)

        self.idf = [math.log((n_docs + 1) / (d + 1)) + 1 for d in df]

        matrix = []
        for row in tf:
            weighted = [row[j] * self.idf[j] for j in range(len(self.features))]
            norm = math.sqrt(sum(x * x for x in weighted)) or 1.0
            matrix.append([x / norm for x in weighted])
        return matrix

    def top_terms(self, row: List[float], n: int = 5) -> List[Tuple[str, float]]:
        idxs = sorted(range(len(row)), key=lambda i: row[i], reverse=True)[:n]
        return [(self.features[i], round(row[i], 4)) for i in idxs if row[i] > 0]

class CyberEntityExtractor:
    PATTERNS = {
        "PRIVACY_TERM": [r"ข้อมูลส่วนบุคคล", r"ความยินยอม", r"เจ้าของข้อมูล", r"ข้อมูลสุขภาพ", r"บัตรประชาชน"],
        "CYBER_TERM": [r"ระบบคอมพิวเตอร์", r"รหัสผ่าน", r"มัลแวร์", r"ฐานข้อมูล", r"เว็บไซต์", r"ข้อมูลจราจรทางคอมพิวเตอร์"],
        "RISK_ACTION": [r"เผยแพร่", r"เข้าถึง", r"หลอกลวง", r"แก้ไขข้อมูล", r"ดักรับ", r"โจมตี", r"ขายรายชื่อ", r"ปกปิดตัวตน"],
        "COMPLIANCE_ACTION": [r"เข้ารหัส", r"แต่งตั้ง", r"แจ้งเหตุ", r"กำหนดสิทธิ", r"สำรองข้อมูล", r"ยืนยันตัวตน"]
    }

    def extract(self, text: str) -> List[Dict]:
        items = []
        for entity_type, patterns in self.PATTERNS.items():
            for pattern in patterns:
                for match in re.finditer(pattern, text):
                    items.append({
                        "entity_type": entity_type,
                        "value": match.group(0),
                        "position": match.start()
                    })
        items.sort(key=lambda x: x["position"])
        return items

def label_distribution(samples: List[Dict]) -> Dict[str, int]:
    counter = Counter(s["label"] for s in samples)
    return dict(counter)

def keyword_frequency(tokenized_docs: List[List[str]], top_n: int = 15) -> List[Tuple[str, int]]:
    counter = Counter(tok for doc in tokenized_docs for tok in doc)
    return counter.most_common(top_n)

def demo():
    texts, samples = load_dataset(DATA_PATH)
    tokenizer = ThaiSimpleTokenizer()
    tokenized = tokenizer.tokenize_corpus(texts)

    tfidf = SimpleTFIDF(max_features=60)
    matrix = tfidf.fit_transform(tokenized)

    extractor = CyberEntityExtractor()

    print("=== Thai Cyber + PDPA NLP Demo ===")
    print(f"documents: {len(texts)}")
    print("label distribution:", label_distribution(samples))
    print("top keywords:", keyword_frequency(tokenized, top_n=12))
    print()

    for i in range(3):
        print(f"[document {i+1}]")
        print(texts[i])
        print("tokens:", tokenized[i][:12])
        print("top tfidf:", tfidf.top_terms(matrix[i], n=6))
        print("entities:", extractor.extract(texts[i]))
        print()

if __name__ == "__main__":
    demo()
