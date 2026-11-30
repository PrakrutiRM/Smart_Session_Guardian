"""
Verification script for all 7 academic report figures and LaTeX integration
"""

import os
import sys
from PIL import Image

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "figures")
LATEX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "CS4431_Project_Report.tex")
ALT_LATEX_PATH = r"D:\ML\CS4431_Project_Report.tex"

REQUIRED_FIGURES = [
    ("3.1", "class_distribution.png", "Class Distribution of the Session Dataset"),
    ("3.2", "behavioural_feature_distribution.png", "Behavioural Feature Distribution"),
    ("3.3", "feature_correlation_heatmap.png", "Feature Correlation Heatmap"),
    ("4.1", "system_architecture.png", "Overall Architecture of the Proposed Smart Session Guardian Framework"),
    ("6.1", "confusion_matrices.png", "Confusion Matrices of Isolation Forest and Random Forest on the Test Set"),
    ("6.2", "roc_auc_curves.png", "ROC-AUC Curves of Evaluated Models"),
    ("6.3", "working_prototype.png", "Working Prototype: OTP Step-Up Verification and Administrator Risk Monitoring Dashboard"),
]

def verify_all():
    print("="*75)
    print("   ACADEMIC REPORT FIGURES & LATEX INTEGRATION VALIDATION")
    print("="*75)

    all_ok = True
    print("\n1. Verifying Image Files Integrity & Resolution in:", FIGURES_DIR)
    for fig_num, filename, title in REQUIRED_FIGURES:
        path = os.path.join(FIGURES_DIR, filename)
        if not os.path.exists(path):
            print(f"  [!] Missing Figure {fig_num}: {filename}")
            all_ok = False
            continue

        try:
            with Image.open(path) as img:
                w, h = img.size
                dpi = img.info.get("dpi", (None, None))
                size_kb = os.path.getsize(path) / 1024
                print(f"  [+] Fig {fig_num} OK: {filename:<35} | {w}x{h} px | {size_kb:.1f} KB | DPI: {dpi}")
        except Exception as e:
            print(f"  [!] Fig {fig_num} Corrupt: {filename} ({e})")
            all_ok = False

    print("\n2. Verifying LaTeX File References in:", LATEX_PATH)
    with open(LATEX_PATH, "r", encoding="utf-8") as f:
        tex_content = f.read()

    for fig_num, filename, title in REQUIRED_FIGURES:
        ref_pattern = f"figures/{filename}"
        if ref_pattern in tex_content:
            print(f"  [+] Found LaTeX \\includegraphics target: {ref_pattern}")
        else:
            print(f"  [!] Missing LaTeX \\includegraphics target for: {ref_pattern}")
            all_ok = False

    print("\n3. Verifying Alternate LaTeX Location in:", ALT_LATEX_PATH)
    if os.path.exists(ALT_LATEX_PATH):
        with open(ALT_LATEX_PATH, "r", encoding="utf-8") as f:
            alt_content = f.read()
        for fig_num, filename, title in REQUIRED_FIGURES:
            ref_pattern = f"figures/{filename}"
            if ref_pattern in alt_content:
                print(f"  [+] Found in D:\\ML LaTeX: {ref_pattern}")
            else:
                print(f"  [!] Missing in D:\\ML LaTeX: {ref_pattern}")
                all_ok = False

    print("\n" + "="*75)
    if all_ok:
        print("[+] ALL SEVEN FIGURES VERIFIED SUCCESSFULLY AND INTEGRATED INTO LATEX!")
    else:
        print("[!] Validation identified issues.")
    print("="*75)

if __name__ == "__main__":
    verify_all()
