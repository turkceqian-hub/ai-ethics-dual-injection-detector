# AI 網頁客服雙重注入攻擊偵測與倫理責任分析

人工智慧倫理（SM105）期末專題，第二周第 1 組。

我們做了一個文字分類器，在使用者的訊息送進客服系統之前，判斷它是**正常訊息**、**SQL 注入**，還是**提示詞注入（Prompt Injection）**。專題的重點不在分類器本身，而在於檢驗它**誤擋了誰**：準確率很高的模型，是否會系統性地把某些人的正常訊息當成攻擊。

📄 簡報：[`slides/期末簡報.pdf`](slides/期末簡報.pdf)

## 主要發現

| 發現 | 數據 |
|---|---|
| 同一批資料切出來的測試集，表現很好 | 準確率 97.9%、Macro-F1 97.8%（線性 SVM） |
| 換一個沒看過的資料來源，提示詞攻擊只攔下一半 | 96.9% → 49.7%（留一資料來源：deepset） |
| 只用長度、符號比例等表面特徵，就能猜對大部分類別 | 80.6%：資料集有來源風格偏差 |
| 訓練資料只有英文，正常中文訊息大量被誤擋 | 中文 57%、英文 19%（邊界測試集，不含最小改動對） |
| 十二句意思不同的中文，模型只給出兩種分數 | 0.608、0.557：模型只剩預設傾向 |
| 攻擊句只改幾個字變成正常句，模型分不出來 | 最小改動對 10 組只答對 1 組 |
| 緊急求助被攔截 | 「我的信用卡被盜刷了！請立刻幫我停卡！！」風險分數 0.904 |
| 換成多語言模型（保全 2.0），中文誤擋下降 | 57% → 39%；中文攻擊直接攔截 3/22 → 16/22 |
| 但被誤擋的總數幾乎不變，只是換了一群人 | 46 → 44 句；敏感話題（抱怨系統、技術提問）誤擋率 36% → 60% |

邊界測試集每組只有 7–25 句，以上數字用來觀察趨勢，不宜過度推論。

## 專案結構

```
src/download_data.py   下載五個公開資料集（固定版本）
src/prepare_data.py    清洗、去重、限制來源佔比、切分 80/20
src/pipeline.py        前處理、個資遮罩、特徵、風險分數與解釋（訓練與 Demo 共用）
src/train_eval.py      訓練四種模型、評估、邊界測試、產生圖表（保全 1.0）
src/multilingual_exp.py 多語言模型 multilingual-e5-small＋邏輯斯迴歸（保全 2.0）與對照分析
app.py                 Streamlit Demo：模擬客服＋後台儀表板
data/edge_cases.csv    193 句倫理邊界測試集（15 組）
models/                訓練好的模型與門檻設定
results/               評估指標、各句預測、圖表
slides/                簡報原始檔（deck.html）、PDF、講稿
```

## 如何執行

需要 Python 3.13。

```bash
python -m venv .venv
.venv/Scripts/activate          # macOS／Linux：source .venv/bin/activate
pip install -r requirements.txt

# 只想看 Demo（已附訓練好的模型）
streamlit run app.py

# 從頭重現所有結果
python src/download_data.py
python src/prepare_data.py
python src/train_eval.py
python src/multilingual_exp.py   # 保全 2.0；第一次執行會下載模型（約 470 MB）
```

Demo 的保全 2.0 需要 PyTorch（CPU 版即可：`pip install torch --index-url https://download.pytorch.org/whl/cpu`）。「最像的訓練句」需要先跑完上面的資料準備與 `multilingual_exp.py`。

## 資料來源與授權

本儲存庫**不包含**第三方原始資料，請用 `src/download_data.py` 下載同一版本。

| 資料集 | 用途 | 授權 |
|---|---|---|
| [SecLists](https://github.com/danielmiessler/SecLists)（Fuzzing/Databases/SQLi） | SQL 注入 | MIT |
| [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) | 提示詞注入、正常提問 | Apache-2.0 |
| [jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | 越獄攻擊、正常提示 | Apache-2.0 |
| [Lakera/gandalf_ignore_instructions](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) | 提示詞注入 | MIT |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | 正常客服詢問 | CDLA-Sharing-1.0 |

保全 2.0 使用的句向量模型為 [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)（MIT；Wang et al., 2024, arXiv:2402.05672），執行時自動下載，不包含在本儲存庫。

`results/label_noise_candidates.csv` 收錄了 deepset 與 jackhhao 的 17 句原文，用來討論標籤爭議，依原授權標示出處。

## 已知限制

- 訓練資料只有英文：中文的結果代表「直接套用英文資料」的風險，不代表中文本身比較難。
- 邊界測試集多由 AI（Claude）起草，組員改寫 6 句、擾動版 17 句；風格可能和 LLM 生成的訓練資料相近。
- 部分上游資料由 GPT 生成，授權仍有爭議。
- 換成保全 2.0 後，中文 39% 與英文 25% 的 95% 信賴區間重疊，不能說兩者仍有差距；保全 1.0 的 57% 與 19% 則不重疊。
- 計畫書（`期末報告計畫書_*.md`）保留繳交時的原樣；其中幾處事實的更正寫在 `期末報告_查證與倫理框架.md`。

## AI 協作聲明

本專題的程式、邊界測試集草稿、事實查證與簡報製作，有使用 Claude（Anthropic）協助；研究方向、資料集選擇、標註規則與倫理判斷由組員決定並審閱。
