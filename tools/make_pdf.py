"""report/report.md -> report/report.pdf (A4, at most 4 pages) with Microsoft Edge."""
import glob, markdown, os, subprocess, re
from pypdf import PdfReader
R = os.path.abspath("report"); h = markdown.markdown(open("report/report.md", encoding="utf-8").read(), extensions=["tables"])
css = "@page{size:A4;margin:13mm 15mm}body{font:10pt/1.38 'Segoe UI',Arial,sans-serif;color:#191919}h1{font-size:15pt;margin:0 0 4pt}h2{font-size:11.5pt;margin:9pt 0 3pt}p,ul,ol{margin:3.5pt 0}ul,ol{padding-left:15pt}li{margin:1.5pt 0}table{border-collapse:collapse;margin:4pt 0 6pt;font-size:9.2pt}th,td{border-bottom:.5pt solid #ccc;padding:1.6pt 7pt;text-align:left}th{border-bottom:1pt solid #666}img{width:140mm;display:block;margin:3pt auto}tr,img{break-inside:avoid}h2{break-after:avoid}code{font-size:8.6pt}"
open("report/report.html", "w", encoding="utf-8").write(f"<!doctype html><meta charset=utf-8><title>Report</title><style>{css}</style>{h}")
e = next(p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p))
subprocess.run([e, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={R}\\report.pdf", "file:///" + R.replace("\\", "/") + "/report.html"], capture_output=True, timeout=60)
n = len(PdfReader("report/report.pdf").pages); os.remove("report/report.html"); print("pages", n); assert n <= 4
