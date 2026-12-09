# 4 樓真的比較便宜嗎?

統計課期末專題。大家常說 4 樓因為「4」諧音「死」所以比較便宜。我們用內政部實價登錄資料(臺北市、新北市，112 年第 4 季到 115 年第 3 季，共 12 季)檢驗這件事：4 樓是不是真的比較便宜?如果是，原因是忌諱、沒電梯要爬樓梯、屋齡，還是地段?

- 📄 **期末報告**:[report/final_report/期末報告.md](report/final_report/期末報告.md)
- 🏠 **線上估價器**:<https://ismesid.github.io/is-4th-floor-cheaper/estimator/>(輸入房屋條件，看換成 4 樓差多少；第一次開啟要下載約 25 MB 的模型)

## 一句話結論

**4 樓平均比較便宜，但主要是因為 4 樓多半是沒有電梯的老公寓；條件相同時，我們沒有找到超過 2% 的「忌諱折價」。**

| 說法 | 結論 | 主要證據 |
|---|---|---|
| 忌諱說 | 不支持有實務意義的忌諱折價 | 控制所有條件後 4 樓 +0.43%,在 ±2% 內；同一棟樓內比較 −0.28%;各行政區之間沒有差異 |
| 電梯說 | 支持 | 從 3 樓到 4 樓，無電梯公寓比大樓多掉約 3%;加入電梯後 4 樓的價差由 −2.1% 變成 +0.6% |
| 屋齡說 | 部分相關，但獨立影響小 | 4 樓物件平均老 8 年；但老房子和無電梯公寓高度重疊，扣掉電梯後屋齡獨有的部分只有 0.24 個百分點 |
| 地段說 | 部分相關，但獨立影響小 | 行政區對單價影響很大，但扣掉其他條件後只解釋 0.47 個百分點的 4 樓價差；同一區內再控制捷運距離，4 樓價差幾乎不變(+0.45% → +0.41%,EX05 事後探索) |

## 研究怎麼一路追問

每一章用一個方法回答一個問題，回答不了的地方就是下一章的起點。

| 章 | 問題 | 方法 | 答案 |
|---|---|---|---|
| 一 | 4 樓真的比較便宜嗎? | t 檢定 | 是，平均便宜 9.9% |
| 二 | 是忌諱，還是因為沒電梯? | 雙因子 ANOVA | 公寓越高越便宜；大樓的 4 樓看不出凹陷 |
| 三 | 把所有因素放在一起，還剩多少? | 複迴歸、混合模型 | 剩 +0.43%,在 ±2% 內 |
| 四 | 一間房子值多少? | Random Forest、kNN | Random Forest 誤差最小(約 12.8%),並做成網頁估價器 |
| 五 | 房市分成哪幾種? | k-means | 新大樓、老公寓兩群，兩群的 4 樓效果都在 ±2% 內 |

## 資料

- 來源：內政部不動產交易實價查詢服務網(政府資料開放授權條款)。原始 237,238 筆，清理後主要分析樣本 72,008 筆。
- 資料**不放在 GitHub**。下載與讀檔方式見 [data/README.md](data/README.md)。

## 我們怎麼避免「看了結果才改方法」

1. **先鎖定計畫，再看結果**:每一項分析都先寫計畫(樣本、模型、檢定、判讀規則)，經過另一個獨立 AI 審查後在 git 打 tag 鎖定，才開始寫程式。所有計畫和審查紀錄都在 [plan/](plan/README.md)。
2. **先試跑，再正式分析**:依建物抽出約 16% 的資料試跑程式，正式結論只用另外 84%(確認樣本 59,686 筆、40,203 棟)。
3. **同一棟樓的交易彼此相關**:所有 p 值與信賴區間都用以建物為叢集的穩健標準誤。
4. **實務門檻**:事先訂 ±2% 為「有沒有實務意義」的界線，用 TOST 等價檢定判斷，多重比較用 Holm 校正。

## 資料夾結構

```
├── README.md              本檔(專案簡介)
├── AGENTS.md              給 AI 助手的專案規則
├── plan/                  分析計畫與審查紀錄；總覽與進度見 plan/README.md
├── code/
│   ├── download_data.py   下載實價登錄資料
│   ├── preprocessing/     資料清理、樣本切分
│   ├── inclass_analysis/  課堂方法(t 檢定、ANOVA、迴歸、穩健性)
│   ├── extra_analysis/    課堂外方法(Random Forest、k-means、混合模型、估價器匯出)
│   └── tests/             假資料與一致性檢查
├── analysis/              程式產生的結果(表、圖)，不手動修改
├── docs/
│   ├── estimator/         線上估價器(GitHub Pages)
│   └── 新手教學.md         組員的安裝與 Git 操作教學
├── data/                  資料(不在 GitHub 上)
└── report/
    ├── proposal/          題目提案
    ├── mid_report/        期中報告
    └── final_report/      期末報告
```

## 重現結果

需要 Python 3 與 [requirements.txt](requirements.txt) 的套件。在專案根目錄執行:

```bash
pip install -r requirements.txt
python code/download_data.py              # 下載 112S4–115S3 的資料到 data/raw/
python code/preprocessing/clean.py        # 清理(PRE01)
python code/preprocessing/split.py        # 切分探索 / 確認樣本(PRE02)
python code/inclass_analysis/in01_ttest.py
python code/inclass_analysis/in02_anova.py
python code/inclass_analysis/in03_regression.py
python code/inclass_analysis/in04_robustness.py
python code/extra_analysis/ex01_models.py # 其餘 ex0X 程式同理
```

每支程式的檔頭寫明依據的計畫版本；結果寫到 `analysis/<類別>/<計畫編號>/`,開頭標註計畫、程式、執行時間與樣本筆數。隨機種子固定為 20261120。Random Forest 等程式執行時間較長。

## 給組員：和 AI 一起工作

- 第一次用 GitHub 或 VS Code,先看 [新手教學](docs/新手教學.md)。
- 規則寫在 [AGENTS.md](AGENTS.md)。Claude Code、Copilot、Gemini CLI、Codex 會自動讀到(透過 `CLAUDE.md`、`.github/copilot-instructions.md`、`GEMINI.md`);網頁版 AI 讀不到 repo,開新對話時先上傳 `AGENTS.md` 並貼上:

```
請先完整閱讀我上傳的 AGENTS.md,這是我們小組專題的規則，整段對話都要遵守。
我的 GitHub 帳號是 ______。我今天要做的是 ______(例如:IN02 的程式)。
```

- **最重要的規則**:任何跟價格有關的分析，都要等對應的計畫鎖定後才能寫程式。
- `plan/`、`code/`、`analysis/`、規則檔要開分支走 Pull Request,由 repo 管理者 `ismesid` 合併;`report/` 的 md、`docs/` 可以直接推到 `main`。
- Commit 訊息用中文，開頭標計畫編號(例如 `IN02:加入交互作用圖`)。不要 force push、不要上傳 `data/`、不要改已鎖定的計畫。
- 這是公開 repo,**不要寫任何人的真實姓名、學號、email**,組員用 GitHub 帳號稱呼。
