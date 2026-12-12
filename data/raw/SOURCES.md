# 資料來源與授權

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
