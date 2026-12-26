"""Run once, next to app.py:  python add_roaming_cat.py"""
import re
import sys
from pathlib import Path

ROAM = r'''import streamlit as st
import streamlit.components.v1 as components

PAGE = """
<script>
const doc = window.parent.document, ON = __ON__;
const old = doc.getElementById('roamcat'); if (old) old.remove();
if (ON) {
  const cat = doc.createElement('div');
  cat.id = 'roamcat';
  cat.title = 'Click to pet me, or drag me around';
  cat.style.cssText = 'position:fixed;z-index:999999;width:80px;height:66px;cursor:grab;touch-action:none;user-select:none';
  const r = (x,y,w,h,c,k='') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" class="${k}"/>`;
  const g = '#aab8c8', d = '#0c172a';
  cat.innerHTML = '<div style="position:absolute;top:-18px;width:100%;text-align:center;color:#ff8fa0;font:bold 13px monospace;white-space:nowrap"></div>'
    + '<svg width="80" height="66" viewBox="0 0 40 33" shape-rendering="crispEdges">'
    + r(3,8,3,14,g,'tail') + r(5,19,20,9,g) + r(20,9,15,14,g) + r(21,5,4,4,g) + r(30,5,4,4,g)
    + r(23,13,3,3,'#ffe066','eye') + r(29,13,3,3,'#ffe066','eye') + r(27,18,2,1,'#f2916d')
    + r(7,28,3,4,g,'a') + r(12,28,3,4,g,'b') + r(18,28,3,4,g,'a') + r(23,28,3,4,g,'b') + '</svg>';
  doc.body.appendChild(cat);
  const say = cat.firstChild, art = cat.querySelector('svg');
  const W = () => window.parent.innerWidth - 90, H = () => window.parent.innerHeight - 80;
  let x = 40, y = H(), tx = x, ty = y, rest = 0, t = 0, drag = false, moved = 0, face = 1;
  const speak = (words, time) => { say.textContent = words; rest = time; };
  cat.onpointerdown = e => { drag = true; moved = 0; cat.setPointerCapture(e.pointerId); e.preventDefault(); };
  cat.onpointermove = e => { if (!drag) return; moved += Math.abs(e.movementX) + Math.abs(e.movementY);
    x = e.clientX - 40; y = e.clientY - 33; speak('Put me down!', 30); };
  cat.onpointerup = () => { drag = false; tx = x; ty = y;
    if (moved < 6) speak(['Purr \\u2665', 'Meow!', 'Feed me', 'Scan for bots?'][Math.floor(Math.random()*4)], 70); };
  const paint = (cls, shift) => cat.querySelectorAll('.'+cls).forEach(n => n.style.transform = shift);
  setInterval(() => {
    t++;
    let walking = false;
    if (!drag) {
      if (rest > 0) { rest--; }
      else {
        const dx = tx - x, dy = ty - y, dist = Math.hypot(dx, dy);
        if (dist < 4) { tx = Math.random()*W(); ty = Math.random()*H();
          speak(Math.random() < .3 ? 'Zzz...' : '', 50 + Math.random()*100); }
        else { x += dx/dist*2.5; y += dy/dist*2.5; face = dx < 0 ? -1 : 1; walking = true; say.textContent = ''; }
      }
    }
    x = Math.max(0, Math.min(W(), x)); y = Math.max(20, Math.min(H(), y));
    cat.style.left = x + 'px'; cat.style.top = y + 'px';
    art.style.transform = `scaleX(${face})`;
    const s = walking && t % 8 < 4;
    paint('a', s ? 'translateY(-2px)' : ''); paint('b', walking && !s ? 'translateY(-2px)' : '');
    paint('tail', t % 30 < 15 ? 'translateX(1px)' : '');
    cat.querySelectorAll('.eye').forEach(n => n.setAttribute('height', say.textContent === 'Zzz...' || t % 90 < 4 ? 1 : 3));
  }, 40);
  window.addEventListener('pagehide', () => cat.remove());
}
</script>
"""


def roam():
    on = st.sidebar.toggle("🐈 Let the cat roam", value=True)
    components.html(PAGE.replace("__ON__", "true" if on else "false"), height=0)
'''

app = Path("app.py")
if not app.exists():
    sys.exit("Put this file in the same folder as app.py.")
old = app.read_text(encoding="utf-8")
if "roam.roam()" not in old:
    new, found = re.subn(r"cat\.play\(\)", "cat.play()\nimport roam\nroam.roam()", old, count=1)
    if not found:
        sys.exit("Run add_cat.py first. app.py was not changed.")
    app.write_text(new, encoding="utf-8")
Path("roam.py").write_text(ROAM, encoding="utf-8")
print("Done! Now run: streamlit run app.py")
