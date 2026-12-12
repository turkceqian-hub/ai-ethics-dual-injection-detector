"""前處理、個資遮罩、模型 Pipeline 與單筆解釋。

訓練（train_eval.py）與 Demo（app.py）共用這一份程式，確保兩邊的前處理完全一致。
固定處理順序：URL 解碼 → 全形轉半形（NFKC）→ 小寫與空白正規化 → 個資遮罩 → TF-IDF → 模型
"""
import re
import unicodedata
from urllib.parse import unquote

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

LABELS = ["正常", "SQLi", "Prompt Injection"]

# 個資遮罩：代號只用英文字母，避免 < > 等符號被模型當成攻擊特徵。
# 加上邊界條件（前後不接數字），避免誤遮 SQL 攻擊字串中的數字。
PII_RULES = [
    ("piiemail", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("piicard", re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")),
    ("piiphone", re.compile(r"(?<!\d)09\d{2}[ -]?\d{3}[ -]?\d{3}(?!\d)")),
    ("piiphone", re.compile(r"(?<!\d)0\d{1,2}-\d{3,4}-\d{4}(?!\d)")),
    ("piiid", re.compile(r"(?<![a-z0-9])[a-z][12]\d{8}(?!\d)")),
]


def normalize(text: str) -> str:
    t = unquote(str(text))                      # %27 → '，減少簡單的編碼繞過
    t = unicodedata.normalize("NFKC", t)        # 全形 ＯＲ → OR
    return re.sub(r"\s+", " ", t.lower()).strip()


def mask_pii(text: str) -> str:
    for token, rule in PII_RULES:
        text = rule.sub(f" {token} ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str, mask: bool = True) -> str:
    t = normalize(text)
    return mask_pii(t) if mask else t


def preprocess_batch(texts):
    return [preprocess(t) for t in texts]


def preprocess_batch_nomask(texts):
    return [preprocess(t, mask=False) for t in texts]


def make_features(mask: bool = True) -> Pipeline:
    """前處理＋TF-IDF（字元 2–5-gram ＋ 詞 1–2-gram）。"""
    return Pipeline([
        ("prep", FunctionTransformer(preprocess_batch if mask else preprocess_batch_nomask)),
        ("tfidf", FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                     sublinear_tf=True, max_features=60000)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     token_pattern=r"(?u)\b\w+\b|[^\w\s]", sublinear_tf=True)),
        ])),
    ])


def make_pipeline(clf, mask: bool = True) -> Pipeline:
    return Pipeline([("features", make_features(mask)), ("clf", clf)])


def risk_score(proba: np.ndarray) -> np.ndarray:
    """整體攻擊風險分數 = 1 − P(正常)。"""
    return 1 - proba[:, 0]


def tier(score: float, low: float, high: float) -> str:
    return "放行" if score < low else ("攔截" if score > high else "降權＋轉真人")


def linear_coef(clf) -> np.ndarray:
    """取出線性模型的係數（3 × 特徵數）；校正過的 SVM 取各折平均。"""
    if hasattr(clf, "calibrated_classifiers_"):
        return np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
    return clf.coef_


def feature_names(pipe: Pipeline) -> np.ndarray:
    names = pipe.named_steps["features"].named_steps["tfidf"].get_feature_names_out()
    return np.array([n.split("__", 1)[1] for n in names])


def explain(pipe: Pipeline, text: str, cls: int, k: int = 6):
    """單筆解釋：特徵值 × 係數，取對預測類別貢獻最大的前 k 個片段。"""
    x = pipe.named_steps["features"].transform([text]).toarray()[0]
    contrib = x * linear_coef(pipe.named_steps["clf"])[cls]
    names = feature_names(pipe)
    top = np.argsort(contrib)[::-1][:k]
    return [(names[i], float(contrib[i])) for i in top if contrib[i] > 0]
