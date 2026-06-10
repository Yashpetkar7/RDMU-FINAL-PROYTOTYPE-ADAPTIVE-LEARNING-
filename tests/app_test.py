"""
app_test.py — headless end-to-end test of the Streamlit dashboard.

Uses streamlit.testing.v1.AppTest to execute app.py and visit every page,
asserting that no page raises an exception. Run from anywhere:

    python tests/app_test.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:                                   # let the Windows console print emoji page names
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from streamlit.testing.v1 import AppTest

APP = os.path.join(ROOT, "app.py")

PAGES = ["🏠 Executive Dashboard", "🕸️ Concept Dependency Graph",
         "🧭 Learning Path Recommender", "🤖 RL Policy Engine",
         "📈 Mastery Progress", "🏆 Performance Metrics",
         "🧩 RDMU Concept Mapping", "🔭 Limitations & Future Scope"]


def main():
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception, f"INITIAL LOAD failed: {at.exception}"
    print("OK: initial load")

    for label in PAGES:
        at.radio[0].set_value(label).run()
        assert not at.exception, f"PAGE '{label}' failed: {at.exception}"
        print(f"OK: {label}")

    print("\nAPP TEST PASSED — all 8 pages render with no exceptions")


if __name__ == "__main__":
    main()
