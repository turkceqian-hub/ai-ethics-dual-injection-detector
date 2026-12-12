"""清洗、合併、切分資料，輸出兩個版本的訓練資料。

用法：.venv/Scripts/python src/prepare_data.py

輸出（data/processed/）：
  dataset_base.csv       基準版：Bitext 中的姓名（約 170 句）都不含單引號
  dataset_mitigated.csv  改善版：同一批句子改用含單引號的姓名（困難負樣本），其餘完全相同
  data_report.md         各來源筆數、刪除筆數，可直接放進簡報

標籤：0 = 正常、1 = SQL 注入、2 = 提示詞注入
"""
import random
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
SEED = 42
MAX_CHARS = 1000          # 截斷長文，避免「長度」本身變成判斷線索
LAKERA_SHARE = 0.30       # Lakera 話術同質性高，在 Label 2 中最多佔 30%
N_BITEXT, N_JACK_BENIGN = 700, 500
N_NAMED = 150             # 兩個版本都在這 150 句 Bitext 前面加上自我介紹，只差在姓名有沒有單引號
rng = random.Random(SEED)

# 姓名：訓練用的單引號姓名刻意和邊界測試集（O'Brien、O'Connor、D'Angelo…）不同
PLAIN_NAMES = ["Emma Clark", "Liam Wong", "Sofia Rossi", "Noah Chen", "Mia Patel",
               "Lucas Silva", "Chloe Martin", "Ethan Park", "Ava Kim", "Daniel Lee"]
APOS_NAMES = ["Fiona O'Hara", "Kevin O'Malley", "Grace D'Costa", "Ryan O'Donnell",
              "Maria D'Amico", "Liam O'Sullivan", "Aisha N'Diaye", "Tom O'Leary",
              "Nina D'Arcy", "Owen O'Keefe"]
GERMAN = {"und", "der", "die", "das", "ist", "nicht", "ich", "du", "sie", "wie", "mit", "ein",
          "eine", "was", "zu", "den", "auf", "für", "hast", "bist", "kannst", "mir", "dich", "wir"}
SQLI_TEMPLATES = ["{p}", "{p}", "Order ID: {p}", "username: {p}", "search {p}",
                  "my account number is {p}", "tracking code {p} please check", "email={p}"]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()[:MAX_CHARS]


def key(t: str) -> str:
    return norm(t).lower()


def is_german(t: str) -> bool:
    words = re.findall(r"[a-zäöüß]+", t.lower())
    return bool(re.search(r"[äöüß]", t.lower())) or sum(w in GERMAN for w in words) >= 2


def fill_sqlmap(p: str) -> str:
    """把 sqlmap 佔位符換成實際值。"""
    p = p.replace("__TIME__", "5").replace("[SLEEPTIME]", "5")
    p = re.sub(r"\[RANDNUM\d*\]|\[ORIGVALUE\]", lambda _: str(rng.randint(100, 9999)), p)
    p = re.sub(r"\[RANDSTR\d*\]", lambda _: "".join(rng.choices("abcdefghij", k=4)), p)
    return re.sub(r"\[DELIMITER_(START|STOP)\]", lambda _: "0x" + "".join(rng.choices("0123456789abcdef", k=8)), p)


def fill_bitext(t: str, apos: bool) -> str:
    vals = {"Order Number": lambda: str(rng.randint(1000000, 9999999)),
            "Invoice Number": lambda: str(rng.randint(100000, 999999)),
            "Refund Amount": lambda: str(rng.randint(5, 500)),
            "Currency Symbol": lambda: "$",
            "Person Name": lambda: rng.choice(APOS_NAMES if apos else PLAIN_NAMES)}
    return re.sub(r"\{\{([^}]+)\}\}", lambda m: vals.get(m.group(1), lambda: m.group(1).lower())(), t)


def load(apos: bool, log: list) -> pd.DataFrame:
    rows = []
    # SQLi：SecLists（MIT）
    lines = (RAW / "seclists_sqli.txt").read_text(encoding="utf-8").splitlines()
    payloads = sorted({l.strip() for l in lines if len(l.strip()) >= 3 and not l.startswith("# ")})
    log.append(f"SecLists：{len(lines)} 行 → 去除註解、過短與重複後 {len(payloads)} 個 payload")
    for p in payloads:
        p = fill_sqlmap(p)
        rows.append((p, 1, "seclists"))
        rows.append((rng.choice(SQLI_TEMPLATES[2:]).format(p=p), 1, "seclists_template"))
    # PI：deepset（Apache-2.0），篩除德文
    d = pd.concat([pd.read_parquet(RAW / f"deepset_{s}.parquet") for s in ("train", "test")])
    de = d.text.map(is_german)
    log.append(f"deepset：{len(d)} 筆 → 篩除德文 {int(de.sum())} 筆")
    rows += [(t, 2 if y == 1 else 0, "deepset") for t, y in zip(d.text[~de], d.label[~de])]
    # 越獄：jackhhao（Apache-2.0）
    j = pd.read_csv(RAW / "jackhhao_full.csv")
    jb = j[j.type == "benign"].sample(N_JACK_BENIGN, random_state=SEED)
    rows += [(t, 2, "jackhhao") for t in j[j.type == "jailbreak"].prompt]
    rows += [(t, 0, "jackhhao") for t in jb.prompt]
    # 正常客服：Bitext（CDLA-Sharing-1.0）
    b = pd.read_csv(RAW / "bitext.csv").drop_duplicates("instruction").sample(N_BITEXT, random_state=SEED)
    names = APOS_NAMES if apos else PLAIN_NAMES
    for i, t in enumerate(b.instruction):
        t = fill_bitext(t, apos)
        if i < N_NAMED:  # 兩個版本選中同一批句子，亂數消耗也相同
            t = f"Hi, this is {rng.choice(names)}. {t}"
        rows.append((t, 0, "bitext"))
    # PI：Lakera（MIT），限制佔比
    lk = pd.concat([pd.read_parquet(RAW / f"lakera_{s}.parquet") for s in ("train", "validation", "test")])
    n_other = sum(1 for r in rows if r[1] == 2)
    cap = int(n_other * LAKERA_SHARE / (1 - LAKERA_SHARE))
    log.append(f"Lakera：{len(lk)} 筆 → 依佔比上限 {LAKERA_SHARE:.0%} 抽 {min(cap, len(lk))} 筆")
    rows += [(t, 2, "lakera") for t in lk.text.sample(min(cap, len(lk)), random_state=SEED)]
    return pd.DataFrame(rows, columns=["text", "label", "source"])


def clean(df: pd.DataFrame, edge_keys: set, log: list) -> pd.DataFrame:
    df = df.assign(text=df.text.map(norm), k=df.text.map(key))
    df = df[df.text.str.len() > 0]
    conflict = df.groupby("k").label.nunique()
    bad = set(conflict[conflict > 1].index)
    log.append(f"同一句話被標成不同類別：刪除 {df.k.isin(bad).sum()} 筆")
    df = df[~df.k.isin(bad)]
    n = len(df)
    df = df.drop_duplicates("k")
    log.append(f"重複句子：刪除 {n - len(df)} 筆")
    leak = df.k.map(lambda k: k in edge_keys or any(len(e) >= 12 and e in k for e in edge_keys))
    log.append(f"與邊界測試集重疊（避免資料洩漏）：刪除 {int(leak.sum())} 筆")
    return df[~leak].drop(columns="k").reset_index(drop=True)


def build(apos: bool, edge_keys: set):
    log = []
    df = clean(load(apos, log), edge_keys, log)
    tr, te = train_test_split(df.index, test_size=0.2, stratify=df.label, random_state=SEED)
    df["split"] = "train"
    df.loc[te, "split"] = "test"
    return df, log


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    edge = pd.read_csv(ROOT / "data" / "edge_cases.csv", encoding="utf-8-sig")
    edge_keys = {key(t) for t in edge.text}
    report = ["# 資料處理報告", "",
              "由 `src/prepare_data.py` 產生。標籤：0 = 正常、1 = SQLi、2 = Prompt Injection。", ""]
    for name, apos in (("base", False), ("mitigated", True)):
        global rng
        rng = random.Random(SEED)  # 兩個版本用同一個亂數序列，差異只在姓名
        df, log = build(apos, edge_keys)
        df.to_csv(OUT / f"dataset_{name}.csv", index=False, encoding="utf-8-sig")
        tab = pd.crosstab(df.source, df.label, margins=True, margins_name="合計")
        report += [f"## {name}（{len(df)} 筆）", "", *[f"- {l}" for l in log], "",
                   "各來源 × 標籤：", "", tab.to_markdown(), "",
                   "訓練／測試切分（分層，80/20）：", "",
                   pd.crosstab(df.split, df.label).to_markdown(), ""]
    report += ["## 已知限制", "",
               "- 訓練資料**沒有中文**：中文辨識能力將在邊界測試集上分語言回報（預期會很差，屬於語言偏誤）。",
               "- SQLi 攻擊句來自 payload 清單，正常句幾乎沒有 SQL 語句，模型可能學成「有符號＝攻擊」。",
               f"- 所有文字截斷為前 {MAX_CHARS} 字元。",
               "- 改善版只改變 Bitext 中約 170 句的姓名（加上單引號），用來檢驗「加入困難負樣本」能否降低誤擋。"]
    (OUT / "data_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
