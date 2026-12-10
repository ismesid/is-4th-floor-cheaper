"""把 期末報告.md 轉成論文格式的 PDF(A4、標楷體標題、新細明體＋Times New Roman 內文、三線表、頁碼)。

用法:python report/final_report/build_pdf.py --authors <作者檔> [--out 期末報告.pdf]
    作者檔放在 repo 外(公開 repo 不能有姓名、學號):第一行為組別，之後每行「姓名 學號」;# 開頭為註解。
需要：Python 套件 markdown;Microsoft Edge 或 Google Chrome(以無頭模式列印 PDF)。
產生的 PDF 含組員姓名與學號，不要加入 git。
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import tempfile
from datetime import date
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]

CSS = """
@page { size: A4; margin: 25mm 25mm 22mm 25mm;
        @bottom-center { content: counter(page); font-family: 'Times New Roman', serif; font-size: 10pt; } }
html { font-family: 'Times New Roman', 'Noto Serif TC', 'PMingLiU', serif; font-size: 12pt; color: #000; }
body { line-height: 1.6; text-align: justify; margin: 0; }
h1, h2, h3, .authors, .group, figcaption, .tcap, .kw b { font-family: 'Times New Roman', 'DFKai-SB', '標楷體', serif; }
h1 { font-size: 18pt; text-align: center; line-height: 1.4; margin: 0 0 14pt; font-weight: bold; }
.group { text-align: center; font-size: 12pt; margin: 0 0 4pt; }
.authors { text-align: center; font-size: 12pt; line-height: 1.7; margin: 0 0 4pt; }
.authors span { display: inline-block; margin: 0 9pt; }
.date { text-align: center; font-size: 11pt; margin: 0 0 18pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; font-weight: bold; }
h2.abs { text-align: center; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; font-weight: bold; }
h2, h3 { page-break-after: avoid; break-after: avoid; }
p { margin: 0 0 6pt; text-indent: 2em; }
li p, td p, .tcap, .src, figcaption, .kw, blockquote p { text-indent: 0; }
ul, ol { margin: 0 0 6pt; padding-left: 2em; }
li { margin: 0 0 2pt; }
.abstract p { text-indent: 2em; }
.kw { margin-top: 6pt; }
table { border-collapse: collapse; margin: 4pt auto 12pt; font-size: 10.5pt; line-height: 1.4;
        border-top: 1.5px solid #000; border-bottom: 1.5px solid #000; page-break-inside: avoid; }
th { border-bottom: 0.75px solid #000; padding: 4pt 7pt; text-align: center; font-weight: bold; }
td { padding: 3pt 7pt; vertical-align: top; text-align: left; }
td:first-child, .nw { white-space: nowrap; }
table.wide { width: 100%; }
.tcap { text-align: center; font-size: 11pt; margin: 10pt 0 2pt; page-break-after: avoid; }
figure { margin: 8pt 0 12pt; text-align: center; page-break-inside: avoid; }
figure img { max-width: 78%; max-height: 92mm; }
figcaption { font-size: 11pt; margin-top: 3pt; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; white-space: nowrap; }
.src { font-size: 9pt; color: #333; margin: 2pt 0 8pt; text-align: left; }
.todo { color: #8A4F3F; }
p.todo-p, li:has(code), p:has(code) { text-align: left; }
p.keepnext { page-break-after: avoid; }
figure.tall img { max-width: 100%; max-height: 215mm; }
a { color: #000; text-decoration: none; white-space: nowrap; }
h2.newpage { page-break-before: always; }
ul.refs { list-style: none; padding-left: 2em; text-indent: -2em; text-align: left; }
ul.refs li { margin-bottom: 4pt; }
"""


def read_authors(p: Path) -> tuple[str, list[str]]:
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return lines[0], lines[1:]


CJK = "㐀-鿿　-〿＀-￯"   # 中日韓文字、全形標點
_cjk = re.compile(f"[{CJK}]")


def _fullwidth(text: str) -> str:
    """中文語境的半形標點改為全形；數字中的逗號、英文文獻與數學式不變。"""
    def paren(m):
        pre, inner = m.group(1), m.group(2)
        if re.fullmatch(r"[A-Z][^()]*\d{4}[a-z]?|\d{4}[a-z]?", inner):          # 文獻引用 (Holm, 1979)
            return f"{pre}（{inner}）"
        if pre and re.match(r"[A-Za-z√]", pre) and not _cjk.search(inner):
            return m.group(0)                                       # ln(x)、N(0, τ²)
        if _cjk.search(inner) or (pre and _cjk.match(pre)) or re.match(r"[\d%]", pre or ""):
            return f"{pre}（{inner}）"
        return m.group(0)
    for _ in range(2):   # 處理一層巢狀
        text = re.sub(r"(.?)\(([^()]*)\)", paren, text)
    text = re.sub(r"(?<!\d),(?!\s)|(?<=\d),(?!\d)(?!\s)", "，", text)
    text = re.sub(rf"(?<=[{CJK}）]):(?!\s)|:(?=[{CJK}])", "：", text)
    text = re.sub(rf"(?<=[{CJK}）%]);|;(?=[{CJK}])", "；", text)
    text = re.sub(r"^:(?!\s)", "：", text)   # 粗體標題後的冒號
    return text


def _fix_text_nodes(body: str) -> str:
    out, skip = [], 0
    for part in re.split(r"(<[^>]+>)", body):
        if part.startswith("<"):
            tag = re.match(r"</?(\w+)", part)
            if tag and tag.group(1) in ("code", "a"):
                skip += -1 if part.startswith("</") else 1
            out.append(part)
        else:
            out.append(part if skip or not _cjk.search(part) else _fullwidth(part))
    return "".join(out)


def build_html(md_text: str, group: str, members: list[str]) -> str:
    # 拿掉 repo 用的版本說明(第一個 > 區塊)
    md_text = re.sub(r"^> 期末報告 v.*?\n\n", "", md_text, count=1, flags=re.M | re.S)
    body = markdown.markdown(md_text, extensions=["tables"])
    head = (f'<p class="group">{html.escape(group)}</p>'
            f'<p class="authors">{"".join(f"<span>{html.escape(m)}</span>" for m in members)}</p>'
            f'<p class="date">{date.today().year - 1911} 年 {date.today().month} 月</p>')
    body = body.replace("<!-- AUTHORS -->", head)
    # 短儲存格(標籤、數字)不換行，避免「忌諱 / 說」這種斷法；長句照常換行
    def short_cell(m):
        segs = [re.sub(r"<[^>]+>", "", x) for x in re.split(r"<br\s*/?>", m.group(3))]
        if max(len(x) for x in segs) <= 16:
            return f'<{m.group(1)}{m.group(2)} class="nw">{m.group(3)}</{m.group(1)}>'
        return m.group(0)
    body = re.sub(r"<(td|th)([^>]*)>(.*?)</\1>", short_cell, body, flags=re.S)
    # 有長句的表格撐滿版面寬度，減少換行
    def wide_table(m):
        return m.group(0).replace("<table>", '<table class="wide">', 1) if "<td>" in m.group(0) or re.search(r"<td(?![^>]*nw)", m.group(0)) else m.group(0)
    body = re.sub(r"<table>.*?</table>", wide_table, body, flags=re.S)
    # 圖：<p><img alt="圖 1 說明" src=...></p> → figure
    def fig(m):
        alt, src = m.group(1), m.group(2)
        if src.startswith("../"):
            src = (HERE / src).resolve().as_uri()
        cap = re.sub(r"^(圖 \d+)\s*", r"\1　", alt)
        cls = ' class="tall"' if "各行政區的 4 樓效果" in alt else ""
        return f'<figure{cls}><img src="{src}" alt="{alt}"><figcaption>{cap}</figcaption></figure>'
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)"\s*/?></p>', fig, body)
    # 表標題
    body = re.sub(r"<p><strong>(表 [A-Z]?\d+)</strong>\s*(.*?)</p>", r'<p class="tcap">\1　\2</p>', body)
    # 來源
    # 待補標記上色；只有粗體小標加冒號的段落不和下一段分頁
    body = re.sub(r"【待補[^】]*】", lambda m: f'<span class="todo">{m.group(0)}</span>', body)
    body = re.sub(r'<p>(<span class="todo">[^<]*</span>)</p>', lambda m: f'<p class="todo-p">{m.group(1)}</p>', body)
    body = re.sub(r"<p>(<strong>[^<]*</strong>[:：])</p>", r'<p class="keepnext">\1</p>', body)
    body = re.sub(r"<blockquote>\s*<p>來源:(.*?)</p>\s*</blockquote>", r'<p class="src">資料來源：\1</p>', body, flags=re.S)
    # 摘要、關鍵詞
    body = body.replace("<h2>摘要</h2>", '<h2 class="abs">摘要</h2>')
    body = re.sub(r"<p><strong>關鍵詞</strong>:(.*?)</p>", r'<p class="kw"><b>關鍵詞：</b>\1</p>', body)
    # 中文標點(參考文獻以後不改)
    refs, app = body.index("<h2>參考文獻</h2>"), body.index("<h2>附錄 A")
    body = _fix_text_nodes(body[:refs]) + body[refs:app] + _fix_text_nodes(body[app:])
    # 參考文獻、附錄換頁
    body = re.sub(r"<h2>參考文獻</h2>\s*<ul>", '<h2 class="newpage">參考文獻</h2><ul class="refs">', body)
    body = body.replace("<h2>附錄 A", '<h2 class="newpage">附錄 A', 1)
    return f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>期末報告</title><style>{CSS}</style></head><body>{body}</body></html>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authors", required=True)
    ap.add_argument("--md", default=str(HERE / "期末報告.md"))
    ap.add_argument("--out", default=str(HERE / "期末報告.pdf"))
    a = ap.parse_args()
    group, members = read_authors(Path(a.authors))
    page = build_html(Path(a.md).read_text(encoding="utf-8"), group, members)
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        raise SystemExit("找不到 Edge 或 Chrome")
    with tempfile.TemporaryDirectory() as td:
        h = Path(td) / "report.html"
        h.write_text(page, encoding="utf-8")
        out = Path(a.out).resolve()
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={out}", h.as_uri()], check=True, capture_output=True, timeout=180)
    print(f"完成:{out}")


if __name__ == "__main__":
    main()
