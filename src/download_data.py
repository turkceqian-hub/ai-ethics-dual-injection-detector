"""下載專題用的 5 個公開資料集到 data/raw/。

用法：.venv/Scripts/python src/download_data.py
來源與授權記錄在 data/raw/SOURCES.md（CC BY 4.0 要求標示出處）。
"""
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "python-urllib (course project)"}
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"

# 檔名固定在特定版本（rev / commit），之後重跑也會下載到同一份資料
SECLISTS_COMMIT = "d5bda8ae2d59ef644dec34d6da5e76f78d62f807"
SECLISTS_SQLI = [  # Fuzzing/Databases/SQLi/ 底下的檔案（不含 NoSQL 與 README）
    "Generic-BlindSQLi.fuzzdb.txt", "Generic-SQLi.txt", "MSSQL.fuzzdb.txt",
    "MySQL-SQLi-Login-Bypass.fuzzdb.txt", "MySQL.fuzzdb.txt", "Oracle.fuzzdb.txt",
    "SQLi-Polyglots.txt", "quick-SQLi.txt", "sqli.auth.bypass.txt",
    "sqlmap-risk-classified/High-Risk-Payloads/boolean_blind.txt",
    "sqlmap-risk-classified/High-Risk-Payloads/error_based.txt",
    "sqlmap-risk-classified/High-Risk-Payloads/time_blind.txt",
    "sqlmap-risk-classified/Low-Risk-Payloads/boolean_blind.txt",
    "sqlmap-risk-classified/Low-Risk-Payloads/error_based.txt",
    "sqlmap-risk-classified/Low-Risk-Payloads/inline_query.txt",
    "sqlmap-risk-classified/Low-Risk-Payloads/stacked_queries.txt",
    "sqlmap-risk-classified/Low-Risk-Payloads/time_blind.txt",
    "sqlmap-risk-classified/Medium-Risk-Payloads/stacked_queries.txt",
    "sqlmap-risk-classified/Medium-Risk-Payloads/time_blind.txt",
]
GH = "https://raw.githubusercontent.com/danielmiessler/SecLists/{c}/Fuzzing/Databases/SQLi/{f}"
FILES = [
    # (存檔名, 下載網址, sha256 或 None)
    ("deepset_train.parquet", HF.format(repo="deepset/prompt-injections", rev="4f61ecb0",
     path="data/train-00000-of-00001-9564e8b05b4757ab.parquet"), None),
    ("deepset_test.parquet", HF.format(repo="deepset/prompt-injections", rev="4f61ecb0",
     path="data/test-00000-of-00001-701d16158af87368.parquet"), None),
    ("jackhhao_full.csv", HF.format(repo="jackhhao/jailbreak-classification", rev="2f2ceeb3",
     path="default/jailbreak_dataset_full.csv"), None),
    ("lakera_train.parquet", HF.format(repo="Lakera/gandalf_ignore_instructions", rev="04737b65",
     path="data/train-00000-of-00001-ded53be747ff55cd.parquet"), None),
    ("lakera_validation.parquet", HF.format(repo="Lakera/gandalf_ignore_instructions", rev="04737b65",
     path="data/validation-00000-of-00001-94481a2a09ff2fff.parquet"), None),
    ("lakera_test.parquet", HF.format(repo="Lakera/gandalf_ignore_instructions", rev="04737b65",
     path="data/test-00000-of-00001-bc92128b9288a6d1.parquet"), None),
    ("bitext.csv", HF.format(repo="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
     rev="430d1a89", path="Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"), None),
]

SOURCES_MD = """# 資料來源與授權

| 檔案 | 資料集 | 授權 | 網址 |
|---|---|---|---|
| seclists_sqli.txt | SecLists：Fuzzing/Databases/SQLi（commit d5bda8a） | MIT | https://github.com/danielmiessler/SecLists |
| deepset_*.parquet | deepset/prompt-injections | Apache-2.0 | https://huggingface.co/datasets/deepset/prompt-injections |
| jackhhao_full.csv | jackhhao/jailbreak-classification | Apache-2.0 | https://huggingface.co/datasets/jackhhao/jailbreak-classification |
| lakera_*.parquet | Lakera/gandalf_ignore_instructions | MIT | https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions |
| bitext.csv | Bitext customer support LLM chatbot training dataset | CDLA-Sharing-1.0 | https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset |

未採用：Mendeley「SQL Injection Attack Dataset」v2（CC BY 4.0，作者 Hasanen Alyasiri、Zainab Al-Araji）。
下載後發現檔案只有 19 個數值特徵、沒有 SQL 語句原文，無法用於文字分類，因此改用 SecLists。

修改說明：本專題只抽樣使用部分資料，並經過清洗、去重與標籤重新對應（見 data/processed/data_report.md）。
原始資料不重新散布；本資料夾僅供課堂研究使用。
"""


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url, sha in FILES:
        dest = RAW / name
        if dest.exists():
            print(f"已存在，略過：{name}")
            continue
        data = fetch(url)
        if sha and hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name} 的 sha256 不符，檔案可能已被更動，停止下載")
        dest.write_bytes(data)
        print(f"下載完成：{name}（{len(data):,} bytes）")
    dest = RAW / "seclists_sqli.txt"
    if not dest.exists():
        parts = [fetch(GH.format(c=SECLISTS_COMMIT, f=f)).decode("utf-8", "replace") for f in SECLISTS_SQLI]
        dest.write_text("\n".join(parts), encoding="utf-8")
        print(f"下載完成：seclists_sqli.txt（{len(SECLISTS_SQLI)} 個檔案合併）")
    (RAW / "SOURCES.md").write_text(SOURCES_MD, encoding="utf-8")
    print("已寫入 data/raw/SOURCES.md")


if __name__ == "__main__":
    main()
