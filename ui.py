"""CyberGuard UI: pixel server-room theme, animated scene and login."""
import base64
import hashlib
import hmac
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import streamlit as st

DB = Path(__file__).resolve().parent / "users.db"
_banner_slot = None

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@500;700&display=swap');
.stApp { background:#111f36; color:#cfe0f5; }
h1,h2,h3,.brand { font-family:'Pixelify Sans',monospace !important; color:#e8f4ff !important; }
.brand { font-size:2.4rem; font-weight:700; }
.block-container { padding-top:3.5rem; max-width:1400px; }
[data-testid="stSidebar"] { background:#0c172a; border-right:4px solid #2f5580; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  width:100%; padding:10px 12px; margin-bottom:6px; background:#182b49;
  border:2px solid #2f5580; border-radius:2px; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:#23466d; border-color:#7cf2a4; box-shadow:4px 4px 0 #060d19; }
[data-testid="stMetric"], [data-testid="stForm"], [data-testid="stFileUploader"] {
  background:#182b49; border:3px solid #2f5580; border-radius:2px;
  padding:14px; box-shadow:5px 5px 0 #060d19; }
[data-testid="stMetricValue"] { color:#7cf2a4 !important; font-family:'Pixelify Sans',monospace; }
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
  background:#7cf2a4; color:#0c172a; border:0; border-radius:2px;
  font-weight:700; box-shadow:4px 4px 0 #060d19; }
.stButton button p, .stDownloadButton button p, .stFormSubmitButton button p { color:#0c172a; }
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
  background:#f2916d; color:#0c172a; }
img.scene { width:100%; border:4px solid #2f5580; box-shadow:6px 6px 0 #060d19; }
</style>
"""


def _r(x, y, w, h, color, cls="", delay=0.0):
    extra = f' class="{cls}" style="animation-delay:{delay}s"' if cls else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"{extra}/>'


def _fish(y, color, delay):
    body = (_r(0, 4, 24, 12, color) + _r(6, 0, 12, 20, color) + _r(24, 8, 6, 4, color)
            + _r(30, 2, 6, 16, color) + _r(4, 6, 4, 4, "#0c172a"))
    return (f'<g transform="translate(0,{y})"><g class="swim" '
            f'style="animation-delay:{delay}s">{body}</g></g>')


@st.cache_data
def scene(count=0):
    green, orange, dark, mid, blue = "#7cf2a4", "#f2916d", "#0c172a", "#2f5580", "#4f9ee0"
    s = [_r(0, 0, 960, 320, "#1d3557"), _r(0, 150, 960, 170, "#2b3a6b"),
         _r(0, 142, 960, 10, dark), _r(0, 302, 960, 18, dark)]
    # pipes and cables
    for x, y, w, h in [(330, 0, 8, 90), (338, 82, 70, 8), (560, 40, 180, 8),
                       (732, 48, 8, 100), (420, 150, 6, 90), (420, 236, 80, 6),
                       (496, 190, 6, 52), (610, 150, 6, 140)]:
        s.append(_r(x, y, w, h, dark))
    # server racks with blinking LEDs
    for bx, by, bw, bh in [(30, 20, 100, 122), (400, 80, 150, 62), (760, 24, 170, 118),
                           (40, 165, 90, 90), (640, 60, 60, 82), (560, 190, 90, 112)]:
        s += [_r(bx, by, bw, bh, mid), _r(bx + 6, by + 6, bw - 12, bh - 12, dark)]
        for i, ly in enumerate(range(by + 14, by + bh - 12, 14)):
            for j, lx in enumerate(range(bx + 14, bx + bw - 14, 22)):
                s.append(_r(lx, ly, 8, 5, orange if (i + j) % 4 == 0 else green,
                            "blink", ((i * 3 + j * 5) % 11) / 5))
    # fish tank
    s += [_r(150, 185, 210, 117, mid), _r(156, 195, 198, 101, blue),
          '<svg x="156" y="195" width="198" height="101">',
          _fish(10, "#a8f0ff", 0), _fish(40, orange, -3), _fish(70, "#a8f0ff", -6), "</svg>"]
    # oscilloscope with a moving signal
    s += [_r(390, 248, 150, 54, mid), _r(398, 254, 90, 38, dark),
          f'<path class="wave" d="M402 273 q10 -20 20 0 t20 0 t20 0 t20 0" '
          f'fill="none" stroke="{green}" stroke-width="4"/>',
          _r(500, 258, 30, 8, orange), _r(500, 274, 30, 8, green)]
    # monitor, sleeping cat on top, breathing and tail flick
    s += [_r(730, 196, 160, 106, mid), _r(742, 208, 136, 76, dark)]
    for i, w in enumerate([90, 60, 110, 40]):
        s.append(_r(752, 220 + i * 14, w, 5, green, "blink", i * 0.4))
    cat = "#8c9bab"
    s += ['<g class="breathe">', _r(752, 166, 92, 30, cat), _r(764, 156, 66, 10, cat),
          _r(834, 162, 36, 34, cat), _r(836, 152, 8, 10, cat), _r(860, 152, 8, 10, cat),
          _r(842, 177, 8, 3, dark), _r(857, 177, 8, 3, dark), "</g>",
          '<g class="tail">', _r(744, 184, 12, 40, cat), _r(750, 220, 14, 8, cat), "</g>"]
    for i, (x, y) in enumerate([(878, 140), (892, 122), (908, 102)]):
        s.append(f'<text x="{x}" y="{y}" class="blink" style="animation-delay:{i*.3}s" '
                 f'fill="#e8f4ff" font-family="monospace" font-size="{14+i*4}">z</text>')
    # black cat on the shelf, green eyes
    s += [_r(190, 104, 70, 38, dark), _r(244, 80, 36, 34, dark), _r(246, 70, 8, 10, dark),
          _r(270, 70, 8, 10, dark), _r(176, 130, 14, 46, dark),
          _r(252, 92, 6, 5, green, "blink", 1), _r(266, 92, 6, 5, green, "blink", 1)]
    # red threat counter
    s += [_r(20, 262, 150, 42, dark),
          f'<text x="32" y="293" fill="#ff6b81" font-family="monospace" font-size="30" '
          f'letter-spacing="3">{count:06d}</text>']
    style = """<style>
    .blink{animation:blink 2s steps(1) infinite}
    @keyframes blink{50%{opacity:.2}}
    .swim{animation:swim 9s linear infinite}
    @keyframes swim{from{transform:translateX(200px)}to{transform:translateX(-40px)}}
    .wave{stroke-dasharray:14 6;animation:wave 1s linear infinite}
    @keyframes wave{to{stroke-dashoffset:-40}}
    .breathe{animation:breathe 3s steps(2) infinite}
    @keyframes breathe{50%{transform:translateY(3px)}}
    .tail{animation:tail 4s steps(2) infinite}
    @keyframes tail{50%{transform:translateX(-6px)}}
    @media (prefers-reduced-motion:reduce){*{animation:none!important}}
    </style>"""
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 320" '
           'shape-rendering="crispEdges">' + style + "".join(s) + "</svg>")
    data = base64.b64encode(svg.encode()).decode()
    return f'<img class="scene" alt="Pixel server room" src="data:image/svg+xml;base64,{data}">'


# ---------- accounts (salted PBKDF2 hashes in SQLite) ----------
def _db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS users "
                "(name TEXT PRIMARY KEY, salt BLOB, hash BLOB)")
    return con


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)


def _create(name, password):
    salt = os.urandom(16)
    try:
        with closing(_db()) as con, con:
            con.execute("INSERT INTO users VALUES (?,?,?)", (name, salt, _hash(password, salt)))
        return True
    except sqlite3.IntegrityError:
        return False


def _check(name, password):
    with closing(_db()) as con:
        row = con.execute("SELECT salt, hash FROM users WHERE name=?", (name,)).fetchone()
    return bool(row) and hmac.compare_digest(_hash(password, row[0]), row[1])


def _login_page():
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        st.markdown('<div class="brand">🛡️ Botnet Traffic Detection</div>' + scene(),
                    unsafe_allow_html=True)
        login, signup = st.tabs(["Log in", "Sign up"])
        with login, st.form("login"):
            name = st.text_input("Username").strip().lower()
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", use_container_width=True):
                if _check(name, password):
                    st.session_state.user = name
                    st.rerun()
                st.error("Wrong username or password.")
        with signup, st.form("signup"):
            new = st.text_input("Choose a username").strip().lower()
            p1 = st.text_input("Choose a password", type="password")
            p2 = st.text_input("Confirm password", type="password")
            if st.form_submit_button("Create account", use_container_width=True):
                if len(new) < 3 or len(p1) < 8:
                    st.error("Use at least 3 characters for the username and 8 for the password.")
                elif p1 != p2:
                    st.error("The passwords do not match.")
                elif _create(new, p1):
                    st.success("Account created. Open the Log in tab.")
                else:
                    st.error("That username is taken.")


def start():
    """Apply the theme and block the app until the user logs in."""
    st.markdown(CSS, unsafe_allow_html=True)
    if "user" not in st.session_state:
        _login_page()
        st.stop()
    st.sidebar.markdown(f"**Signed in as {st.session_state.user}**")
    if st.sidebar.button("Log out"):
        st.session_state.clear()
        st.rerun()


def banner():
    global _banner_slot
    st.markdown('<div class="brand">🛡️ Botnet Traffic Detection</div>', unsafe_allow_html=True)
    _banner_slot = st.empty()
    counter(0)


def counter(count):
    """Show the number of flagged records on the red pixel display."""
    _banner_slot.markdown(scene(int(count)), unsafe_allow_html=True)
