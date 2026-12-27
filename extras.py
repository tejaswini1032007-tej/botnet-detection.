"""Extra CyberGuard features: effects, threat meter, replay, hosts, map, cat, badges."""
import base64
import html
import math
import time
from contextlib import contextmanager

import pandas as pd
import streamlit as st

import ui

GREEN, ORANGE, RED, DARK, BLUE = "#7cf2a4", "#f2916d", "#ff5c6f", "#0c172a", "#2f5580"
TERM = (f'<div style="background:{DARK};border:3px solid {BLUE};padding:14px;'
        'font-family:monospace;font-size:13px;white-space:pre-wrap;color:#7cf2a4">')


def boot():
    if st.session_state.get("booted"):
        return
    slot, text = st.empty(), ""
    for line in ["starting Botnet Traffic Detection", "loading models", "arming sensors", "waking the cats"]:
        text += f"> {line}... done\n"
        slot.markdown(TERM + text + "</div>", unsafe_allow_html=True)
        time.sleep(0.5)
    slot.empty()
    st.session_state.booted = True


@contextmanager
def scanning(name):
    slot, first = st.empty(), st.session_state.get("scanned") != name
    if first:
        slot.markdown(
            "<style>@keyframes sweep{to{transform:rotate(360deg)}}</style>"
            f'<div style="width:130px;height:130px;margin:auto;border-radius:50%;'
            f'border:4px solid {GREEN};animation:sweep 1s linear infinite;'
            f'background:conic-gradient({GREEN},transparent 25%)"></div>'
            '<p style="text-align:center">Scanning traffic...</p>', unsafe_allow_html=True)
    yield
    if first:
        time.sleep(1.5)
        st.session_state.scanned = name
    slot.empty()


def _alert_banner(count):
    """High threat: red flashing room, cat wakes up."""
    svg = base64.b64decode(ui.scene(count).split("base64,")[1].split('"')[0]).decode()
    eyes = "".join(f'<rect x="{x}" y="172" width="8" height="9" fill="#ffe066"/>'
                   f'<rect x="{x+3}" y="172" width="2" height="9" fill="{DARK}"/>'
                   for x in (842, 857))
    extra = (f'{eyes}<text x="884" y="150" font-size="44" font-family="monospace" fill="{RED}">!</text>'
             f'<rect class="blink" width="960" height="320" fill="{RED}" opacity=".25"/></svg>')
    svg = svg.replace(">z</text>", "></text>")[:-len("</svg>")] + extra
    data = base64.b64encode(svg.encode()).decode()
    ui._banner_slot.markdown(f'<img class="scene" src="data:image/svg+xml;base64,{data}">',
                             unsafe_allow_html=True)


def _meter(pct):
    lit = math.ceil(pct / 5)
    color = RED if pct >= 20 else ORANGE if pct >= 5 else GREEN
    cells = "".join(f'<div style="flex:1;height:26px;background:{color if i < lit else "#182b49"}"></div>'
                    for i in range(20))
    st.markdown(f"**Threat meter: {pct:.2f}% flagged**"
                f'<div style="display:flex;gap:4px;padding:5px;border:3px solid {BLUE}">{cells}</div>',
                unsafe_allow_html=True)


def _badges(data, count):
    earned = st.session_state.setdefault("badges", set())
    checks = {"🏅 First scan complete": True, "🎯 First threat caught": count > 0,
              "📦 Big data: 10,000+ records": len(data) >= 10000}
    for badge, ok in checks.items():
        if ok and badge not in earned:
            earned.add(badge)
            st.toast(badge)
    st.sidebar.markdown("**Badges**  \n" + "  \n".join(sorted(earned)))


def _replay(data, preds):
    st.subheader("Traffic replay")
    st.caption("Replays the first 40 rows of your file. This is not live capture.")
    if not st.button("▶ Start replay"):
        return
    cols = [c for c in ["SrcAddr", "srcip", "DstAddr", "dstip", "Proto", "proto",
                        "TotBytes", "sbytes"] if c in data.columns]
    slot, lines = st.empty(), []
    for i, (row, p) in enumerate(zip(data[cols].head(40).itertuples(index=False), preds)):
        info = html.escape("  ".join(str(v) for v in row))
        color, tag = (RED, "THREAT") if p == 1 else (GREEN, "ok    ")
        lines.append(f'<span style="color:{color}">#{i+1:03d} {tag}  {info}</span>')
        slot.markdown(TERM + "\n".join(lines[-12:]) + "</div>", unsafe_allow_html=True)
        time.sleep(0.15)


def _pick(data, names):
    return next((c for c in names if c in data.columns), None)


def _network(data, preds):
    src, dst = _pick(data, ["SrcAddr", "srcip"]), _pick(data, ["DstAddr", "dstip"])
    st.subheader("Top suspicious hosts")
    if not src:
        st.info("This file has no source IP column, so hosts and the network map are unavailable.")
        return
    bad = data[preds == 1]
    if bad.empty:
        st.success("No flagged hosts.")
        return
    top = bad[src].astype(str).value_counts().head(10)
    st.dataframe(top.rename_axis("Source IP").reset_index(name="Flagged records"),
                 hide_index=True, use_container_width=True)
    if not dst:
        return
    st.subheader("Network map")
    st.caption("The 25 busiest flagged connections. Red lines are flagged traffic.")
    edges = bad[[src, dst]].astype(str).value_counts().head(25).index.tolist()
    nodes = list(dict.fromkeys(n for edge in edges for n in edge))
    pos = {n: (450 + 320 * math.cos(2 * math.pi * i / len(nodes)),
               250 + 200 * math.sin(2 * math.pi * i / len(nodes))) for i, n in enumerate(nodes)}
    parts = [f'<line x1="{pos[a][0]}" y1="{pos[a][1]}" x2="{pos[b][0]}" y2="{pos[b][1]}" '
             f'stroke="{RED}" stroke-width="2"/>' for a, b in edges]
    for n, (x, y) in pos.items():
        parts.append(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" fill="{GREEN}"/>'
                     f'<text x="{x}" y="{y-11}" fill="#e8f4ff" font-size="11" '
                     f'text-anchor="middle">{html.escape(n)}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 500" style="background:{DARK}">'
           + "".join(parts) + "</svg>")
    data64 = base64.b64encode(svg.encode()).decode()
    st.markdown(f'<img class="scene" src="data:image/svg+xml;base64,{data64}">', unsafe_allow_html=True)


def show(page, data, preds, name):
    count = int((preds == 1).sum())
    pct = count / len(preds) * 100
    if pct >= 20:
        _alert_banner(count)
    _meter(pct)
    advice = ("Check the flagged records first." if count else "Nothing was flagged this time.")
    st.info(f"Meow! The model flagged {pct:.1f}% of records as {name.lower()}. {advice}", icon="🐱")
    _badges(data, count)
    if "Live Intel" in page:
        _replay(data, preds)
        _network(data, preds)
