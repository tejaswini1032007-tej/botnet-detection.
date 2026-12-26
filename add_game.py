"""Run once, next to app.py:  python add_game.py"""
import re
import sys
from pathlib import Path

GAME = r'''import numpy as np
import pandas as pd
import streamlit as st

ROUNDS = 10
SHOW = ["Proto", "proto", "service", "Dur", "dur", "Dport", "TotPkts", "spkts", "dpkts",
        "TotBytes", "SrcBytes", "sbytes", "dbytes"]


def _truth(data):
    for col in ["Target", "label"]:
        if col in data.columns:
            return pd.to_numeric(data[col], errors="coerce").to_numpy()
    if "Label" in data.columns:
        return data["Label"].astype(str).str.contains("botnet", case=False).astype(int).to_numpy()
    return None


def _new(truth, key):
    rng = np.random.default_rng()
    bad, good = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    picks = np.concatenate([rng.choice(bad, min(5, len(bad)), replace=False),
                            rng.choice(good, min(5, len(good)), replace=False)])
    rng.shuffle(picks)
    st.session_state.game = dict(key=key, picks=picks.tolist(), i=0, you=0, model=0,
                                 streak=0, best=0, last=None)


def _guess(choice, answer, model_guess):
    s = st.session_state.game
    right = choice == answer
    s["you"] += right
    s["model"] += model_guess == answer
    s["streak"] = s["streak"] + 1 if right else 0
    s["best"] = max(s["best"], s["streak"])
    s["last"] = (right, answer, model_guess)
    s["i"] += 1


def play(page, data, preds, name):
    if "Game" not in page:
        return
    st.header("🎮 Spot the Botnet")
    truth = _truth(data)
    if truth is None or not np.isin(truth, [0, 1]).any():
        st.info("The cat needs answers to check you. Upload a CSV with a Target or label column.")
        return
    key = (name, len(data))
    if st.session_state.get("game", {}).get("key") != key:
        _new(truth, key)
    s = st.session_state.game
    total = len(s["picks"])

    a, b, c = st.columns(3)
    a.metric("🧑 You", s["you"])
    b.metric("🤖 Model", s["model"])
    c.metric("🔥 Streak", s["streak"])
    st.progress(s["i"] / total)

    if s["last"]:
        right, answer, guess = s["last"]
        word = "a BOT" if answer else "normal"
        model_word = "got it right" if guess == answer else "got fooled"
        if right:
            st.success(f"😺 Purrfect! It was {word}. The model {model_word}.")
        else:
            st.error(f"🙀 Hiss! It was {word}. The model {model_word}.")

    if s["i"] >= total:
        if s["you"] > s["model"]:
            st.balloons()
            st.subheader("🏆 You beat the machine!")
        elif s["you"] == s["model"]:
            st.subheader("🤝 A draw. Rematch?")
        else:
            st.subheader("🤖 The model wins this time.")
        rank = ("Cyber Cat Commander" if s["you"] >= 0.8 * total
                else "Packet Detective" if s["you"] >= 0.5 * total else "Curious Kitten")
        st.write(f"Your rank: **{rank}**. Best streak: **{s['best']}**.")
        st.button("🔁 Play again", on_click=_new, args=(truth, key))
        return

    row = s["picks"][s["i"]]
    answer, model_guess = int(truth[row]), int(preds[row])
    st.subheader(f"Suspect {s['i'] + 1} of {total}")
    cols = [col for col in SHOW if col in data.columns]
    boxes = st.columns(3)
    for n, col in enumerate(cols):
        boxes[n % 3].markdown(f"**{col}**  \n`{data.iloc[row][col]}`")
    left, right = st.columns(2)
    left.button("✅ Normal", on_click=_guess, args=(0, answer, model_guess),
                use_container_width=True)
    right.button("🚨 Botnet / attack", on_click=_guess, args=(1, answer, model_guess),
                 use_container_width=True)
'''

app = Path("app.py")
if not app.exists():
    sys.exit("Put this file in the same folder as app.py.")
old = app.read_text(encoding="utf-8")
if "game.play(" in old:
    Path("game.py").write_text(GAME, encoding="utf-8")
    sys.exit("Game updated. Run: streamlit run app.py")

new, menu = re.subn(r'"🛰️ Live Intel"', '"🛰️ Live Intel", "🎮 Game"', old, count=1)
new, call = re.subn(
    r"(?m)^([ \t]*)extras\.show\(.*$",
    lambda m: f"{m[0]}\n{m[1]}import game\n{m[1]}game.play(selected_page, uploaded_data, predictions, uploaded_file.name)",
    new, count=1)
if not (menu and call):
    sys.exit("Run add_extras.py first. app.py was not changed.")

compile(new, "app.py", "exec")
Path("game.py").write_text(GAME, encoding="utf-8")
app.write_text(new, encoding="utf-8")
print("Done! Now run: streamlit run app.py")
