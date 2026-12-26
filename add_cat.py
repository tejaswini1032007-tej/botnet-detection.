"""Run once, next to app.py:  python add_cat.py"""
import re
import sys
from pathlib import Path

CAT = r'''import streamlit as st
import streamlit.components.v1 as components

PAGE = """
<style>
body{margin:0;background:#0c172a;color:#cfe0f5;font:12px monospace;text-align:center}
canvas{width:100%;border:3px solid #2f5580;box-sizing:border-box;cursor:pointer;image-rendering:pixelated}
button{background:#7cf2a4;border:0;padding:6px 10px;margin:4px 2px;font:bold 12px monospace;cursor:pointer}
</style>
<canvas id="c" width="240" height="170"></canvas>
<div><button id="feed">Feed fish</button><button id="ball">Throw ball</button></div>
<div id="msg">Click the cat to pet it</div>
<script>
const c=document.getElementById('c'),g=c.getContext('2d'),msg=document.getElementById('msg');
let x=110,t=0,mouse=110,ball=null,food=null,hearts=[],happy=0,idle=0,score=0;
const R=(a,b,w,h,col)=>{g.fillStyle=col;g.fillRect(Math.round(a),Math.round(b),w,h)};
function wake(text){idle=0;msg.textContent=text}
c.onmousemove=e=>{mouse=e.offsetX*240/c.clientWidth};
c.onclick=e=>{const px=e.offsetX*240/c.clientWidth;
 if(Math.abs(px-x)<32){happy=60;hearts.push({x:x,y:90});wake('Purrrr...')}
 else{ball={x:px,y:20,vy:0};wake('Catch it!')}};
document.getElementById('feed').onclick=()=>{food={x:30+Math.random()*180};wake('Snack time!')};
document.getElementById('ball').onclick=()=>{ball={x:20+Math.random()*200,y:20,vy:0};wake('Catch it!')};
function step(){
 t++;idle++;if(happy)happy--;
 const target=food?food.x:ball?ball.x:null,asleep=idle>300&&target===null;
 if(target!==null){x+=Math.sign(target-x)*Math.min(3,Math.abs(target-x));idle=0}
 if(ball){ball.vy+=.6;ball.y+=ball.vy;if(ball.y>140){ball.y=140;ball.vy*=-.75}
  if(Math.abs(ball.x-x)<14&&ball.y>100){ball=null;happy=50;score++;wake('Caught! Score: '+score)}}
 if(food&&Math.abs(food.x-x)<6){food=null;happy=70;hearts.push({x:x,y:90});wake('Yum!')}
 if(asleep)msg.textContent='Zzz... click to wake';
 R(0,0,240,170,'#1d3557');R(0,148,240,22,'#2f5580');
 const col='#8c9bab',d='#0c172a',y=asleep?118:104+(target!==null?(t%6<3?0:3):0);
 R(x+22,y+(t%40<20?-6:2),8,30,col);R(x-24,y+14,50,28,col);
 R(x-20,y-14,40,32,col);R(x-20,y-24,10,12,col);R(x+10,y-24,10,12,col);
 R(x-18,y+40,10,6,col);R(x+10,y+40,10,6,col);
 const look=Math.max(-3,Math.min(3,(mouse-x)/20));
 for(const ex of [-11,5]){
  if(asleep||happy||t%90<4)R(x+ex,y-1,7,2,d);
  else{R(x+ex,y-5,7,9,'#ffe066');R(x+ex+2+look,y-5,3,9,d)}}
 R(x-2,y+7,4,3,'#f2916d');
 if(ball){R(ball.x-6,ball.y-6,12,12,'#ff5c6f');R(ball.x-2,ball.y-6,3,12,'#f2916d')}
 if(food){R(food.x-8,140,14,8,'#4f9ee0');R(food.x+6,138,5,12,'#4f9ee0')}
 hearts=hearts.filter(h=>h.y>10);
 g.font='16px monospace';g.fillStyle='#ff5c6f';
 for(const h of hearts){h.y-=1.5;g.fillText('\u2665',h.x+Math.sin(h.y/8)*8,h.y)}
 if(asleep){g.fillStyle='#e8f4ff';g.fillText('z Z',x+24,y-24-(t%30)/3)}
}
setInterval(step,40);
</script>
"""


def play():
    with st.sidebar.expander("🐱 Play with the cat"):
        components.html(PAGE, height=280)
'''

app = Path("app.py")
if not app.exists():
    sys.exit("Put this file in the same folder as app.py.")
old = app.read_text(encoding="utf-8")
Path("cat.py").write_text(CAT, encoding="utf-8")
if "cat.play()" in old:
    sys.exit("Cat updated. Run: streamlit run app.py")

new, found = re.subn(r"extras\.boot\(\)", "extras.boot()\nimport cat\ncat.play()", old, count=1)
if not found:
    sys.exit("Run add_extras.py first. app.py was not changed.")
app.write_text(new, encoding="utf-8")
print("Done! Now run: streamlit run app.py")
