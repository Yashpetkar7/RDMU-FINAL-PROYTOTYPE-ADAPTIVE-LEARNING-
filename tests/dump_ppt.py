"""Dump PPT text + element layout for content QA."""
import os
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from pptx import Presentation
from pptx.util import Emu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = Presentation(os.path.join(ROOT, "ppt", "RDMU_Topic3_Adaptive_Learning_Path_RL.pptx"))

for i, s in enumerate(p.slides, 1):
    print(f"\n===== SLIDE {i} =====")
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            t = sh.text_frame.text.replace("\n", " | ")
            print("  T:", t[:160])
        elif sh.shape_type == 13:
            print(f"  [image] top={Emu(sh.top).inches:.2f} h={Emu(sh.height).inches:.2f} "
                  f"left={Emu(sh.left).inches:.2f} w={Emu(sh.width).inches:.2f}")
        elif sh.has_table:
            print(f"  [table] {len(sh.table.rows)}x{len(sh.table.columns)} "
                  f"top={Emu(sh.top).inches:.2f}")
