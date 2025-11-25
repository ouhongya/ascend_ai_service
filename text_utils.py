# text_utils.py
import re
from typing import List, Dict
from collections import Counter
import math

def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def jaccard_similarity(a: str, b: str) -> float:
    set_a = set(a)
    set_b = set(b)
    inter = len(set_a & set_b)
    union = len(set_a | set_b) or 1
    return inter / union

def cosine_similarity(a: str, b: str) -> float:
    va = Counter(a)
    vb = Counter(b)
    all_keys = set(va.keys()) | set(vb.keys())
    dot = sum(va[k] * vb[k] for k in all_keys)
    norm_a = math.sqrt(sum(v * v for v in va.values())) or 1e-6
    norm_b = math.sqrt(sum(v * v for v in vb.values())) or 1e-6
    return dot / (norm_a * norm_b)

def text_similarity(a: str, b: str) -> Dict[str, float]:
    a = normalize_text(a)
    b = normalize_text(b)
    return {
        "jaccard": jaccard_similarity(a, b),
        "cosine": cosine_similarity(a, b),
    }
