"""Run once, next to app.py and ui.py:  python make_new_app.py"""
import re
import sys
from pathlib import Path

app = Path("app.py")
if not app.exists() or not Path("ui.py").exists():
    sys.exit("Put this file in the same folder as app.py and ui.py, then run it from there.")

old = app.read_text(encoding="utf-8")
if "ui.start()" in old:
    sys.exit("app.py is already updated. Nothing to do.")

END = r'""",\s*unsafe_allow_html=True\s*\)'
edits = [
    ("theme", r'st\.markdown\("""\s*<style>.*?</style>\s*' + END,
     lambda m: "import ui\nui.start()"),
    ("header", r'st\.markdown\("""\s*<div style="padding:24px.*?' + END,
     lambda m: "ui.banner()"),
    ("uploader", r"uploaded_file = st\.file_uploader\(",
     lambda m: "uploaded_file = st.sidebar.file_uploader("),
    ("counter", r"(?m)^([ \t]*)positive_count = int\(.*$",
     lambda m: m.group(0) + "\n" + m.group(1) + "ui.counter(positive_count)"),
]

new = old
for name, pattern, replacement in edits:
    new, found = re.subn(pattern, replacement, new, count=1, flags=re.S if name in ("theme", "header") else 0)
    if not found:
        sys.exit(f"Could not find the {name} part. app.py was not changed.")

compile(new, "app.py", "exec")  # stops here if the result has a syntax error

Path("app_old.py").write_text(old, encoding="utf-8")
app.write_text(new, encoding="utf-8")

Path(".streamlit").mkdir(exist_ok=True)
config = Path(".streamlit/config.toml")
if not config.exists():
    config.write_text(
        '[theme]\nbase="dark"\nprimaryColor="#7cf2a4"\nbackgroundColor="#111f36"\n'
        'secondaryBackgroundColor="#182b49"\ntextColor="#cfe0f5"\n',
        encoding="utf-8",
    )

print("Done! Your old code is saved as app_old.py. Now run: streamlit run app.py")
