"""Run once, next to app.py, ui.py and extras.py:  python add_extras.py"""
import re
import sys
from pathlib import Path

app = Path("app.py")
if not app.exists() or not Path("extras.py").exists():
    sys.exit("Run this from the folder that has app.py and extras.py.")
old = app.read_text(encoding="utf-8")
if "import extras" in old:
    sys.exit("Extras are already added.")
if "ui.counter(positive_count)" not in old:
    sys.exit("Run make_new_app.py first.")

edits = [
    ("boot screen", r"ui\.start\(\).*", lambda m: m[0] + "\nimport extras\nextras.boot()"),
    ("menu", r'("📄 Reports & History")(\s*\])', lambda m: m[1] + ', "🛰️ Live Intel"' + m[2]),
    ("scan animation", r"(?m)^([ \t]*)(predictions = np\.asarray\(model\.predict.*)$",
     lambda m: f"{m[1]}with extras.scanning(uploaded_file.name):\n{m[1]}    {m[2]}"),
    ("features", r"(?m)^([ \t]*)ui\.counter\(positive_count\)",
     lambda m: m[0] + f"\n{m[1]}extras.show(selected_page, uploaded_data, predictions, positive_name)"),
]
new = old
for label, pattern, repl in edits:
    new, found = re.subn(pattern, repl, new, count=1)
    if not found:
        sys.exit(f"Could not find the {label} part. app.py was not changed.")

compile(new, "app.py", "exec")
Path("app_before_extras.py").write_text(old, encoding="utf-8")
app.write_text(new, encoding="utf-8")
print("Done! Now run: streamlit run app.py")
