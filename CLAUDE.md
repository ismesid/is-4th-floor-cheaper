@AGENTS.md

## Claude Code 專用補充

- 所有規則以上面匯入的 `AGENTS.md` 為準，這裡只補充 Claude Code 的操作方式。
- **獨立審查**:用 Agent 工具開一個**全新的** general-purpose agent(不能用 fork,不能沿用之前的 agent),prompt 為 `plan/_templates/審查指示.md` 的內容，加上要審查的檔案路徑和輸出路徑。第二次審查再開另一個新的 agent。
- **節省用量**:審查 agent 一律用 Opus(`ismesid` 指定，不用較便宜的模型);第二輪起 prompt 只給上一份審查檔、這一版與差異；最後一輪方法審查和整體方向審查由同一個 agent 一起做(AGENTS.md 第二節第 5 步)。
- **整體方向審查**:最後一次審查通過後，再開一個全新的 general-purpose agent,prompt 為 `plan/_templates/整體方向審查指示.md` 的內容，加上要鎖定的計畫路徑和輸出路徑。
