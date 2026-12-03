#!/usr/bin/env python3
"""Generate the R2.3 vertical Figure 1 from one shared geometry specification."""
from pathlib import Path
import math, os, subprocess
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

HERE=Path(__file__).resolve().parent
W,H=1100,1320

def select_font():
    configured=os.environ.get('FIGURE1_FONT_PATH')
    configured_bold=os.environ.get('FIGURE1_BOLD_FONT_PATH')
    if configured:
        regular=Path(configured)
        if not regular.is_file():raise RuntimeError('FIGURE1_FONT_PATH is not a valid file: '+configured)
        bold=Path(configured_bold) if configured_bold else regular
        if not bold.is_file():raise RuntimeError('FIGURE1_BOLD_FONT_PATH is not a valid file: '+str(bold))
        return regular,bold
    candidates=[]
    candidates += [Path('/System/Library/Fonts/Supplemental/Arial.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
    try:
        found=subprocess.check_output(['fc-match','-f','%{file}\n','DejaVu Sans'],text=True).splitlines()
        candidates.extend(Path(x) for x in found if x)
    except Exception:pass
    candidates += [Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')]
    regular=next((p for p in candidates if p.is_file()),None)
    if not regular:
        raise RuntimeError('No Unicode TrueType font found. Set FIGURE1_FONT_PATH to a valid Unicode .ttf file.')
    bold_candidates=[regular.with_name('Arial Bold.ttf'),regular.with_name(regular.stem+'-Bold'+regular.suffix),regular.with_name('DejaVuSans-Bold.ttf')]
    bold=next((p for p in bold_candidates if p.is_file()),regular)
    return regular,bold

REG,BOLD=select_font()
SVG_FAMILY='Arial, DejaVu Sans, sans-serif'
NODES={
 'index':(170,115,760,72,['HF index cohort','N=20,974'],'selection'),
 'bmi':(170,220,760,72,['BMI available within ±72 h','N=5,339'],'selection'),
 'aligned':(170,325,760,76,['BMI + NT-proBNP aligned within ±72 h','N=3,449'],'selection'),
 'main':(170,438,760,80,['Primary HFpEF/HFrEF population','N=3,088: HFpEF 1,901; HFrEF 1,187'],'main'),
 'ee':(65,570,285,94,["E/e′ model",'N=1,808'],'main'),
 'tr':(407,570,285,94,['TR velocity model','N=2,598'],'main'),
 'la':(750,570,285,94,['Raw LA volume model','N=1,557'],'main'),
 'crossfit':(95,790,610,90,['Cross-fitted prediction/calibration','N=1,055: HFpEF 603; HFrEF 329; HFmrEF 123'],'cross'),
 'three':(95,925,350,84,['Three-marker availability','N=933'],'main'),
 'shared':(300,1050,500,104,['Shared two-group patient set','N=932: HFpEF 603; HFrEF 329','Two parallel analytical uses'],'shared'),
 'common':(365,1200,370,84,['Post hoc common sample','N=907: HFpEF 588; HFrEF 319'],'main'),
 'incremental':(735,905,300,108,['Incremental prediction','N=2,571','BMI not required'],'incremental'),
}
EDGES=[
 ('index','bmi','bottom','top'),('bmi','aligned','bottom','top'),('aligned','main','bottom','top'),
 ('main','ee','bottom_left','top'),('main','tr','bottom','top'),('main','la','bottom_right','top'),
 ('crossfit','shared','bottom_right','top_right'),('three','shared','bottom','top_left'),('shared','common','bottom','top')]
COLORS={'selection':'#E8F1FA','main':'#E6F2E9','cross':'#FFF0DD','shared':'#FCE8D9','incremental':'#F2EAF8','stroke':'#31556F','text':'#142936','panel':'#6B7D88'}

def get_node_bounds(n):
    x,y,w,h,_,_=NODES[n];return x,y,x+w,y+h
def get_anchor_point(n,a):
    x1,y1,x2,y2=get_node_bounds(n);cx=(x1+x2)/2
    return {'top':(cx,y1),'bottom':(cx,y2),'bottom_left':(x1+(x2-x1)*.18,y2),'bottom_right':(x1+(x2-x1)*.82,y2),'top_left':(x1+(x2-x1)*.28,y1),'top_right':(x1+(x2-x1)*.72,y1)}[a]
def route_orthogonal_connector(s,t,sa,ta):
    a=get_anchor_point(s,sa);b=get_anchor_point(t,ta)
    if s=='main':
        lane={'ee':542,'tr':550,'la':558}[t]
        return [a,(a[0],lane),(b[0],lane),b]
    mid=(a[1]+b[1])/2
    return [a,(a[0],mid),(b[0],mid),b]
def validate_node_overlap():
    bad=[];ids=list(NODES)
    for i,a in enumerate(ids):
        ax1,ay1,ax2,ay2=get_node_bounds(a)
        for b in ids[i+1:]:
            bx1,by1,bx2,by2=get_node_bounds(b)
            if min(ax2,bx2)>max(ax1,bx1) and min(ay2,by2)>max(ay1,by1):bad.append((a,b))
    return bad
def segment_hits_box(a,b,box):
    x1,y1=a;x2,y2=b;bx1,by1,bx2,by2=box
    if x1==x2:return bx1<x1<bx2 and max(min(y1,y2),by1)<min(max(y1,y2),by2)
    if y1==y2:return by1<y1<by2 and max(min(x1,x2),bx1)<min(max(x1,x2),bx2)
    return True
def validate_connector_path(s,t,pts):
    bad=[]
    for a,b in zip(pts,pts[1:]):
        if a[0]!=b[0] and a[1]!=b[1]:bad.append('non-orthogonal')
    for n in NODES:
        if n not in (s,t) and any(segment_hits_box(a,b,get_node_bounds(n)) for a,b in zip(pts,pts[1:])):bad.append('intersects '+n)
    return bad
def validate_arrowhead_clearance(t,pts):
    x,y=pts[-1];x1,y1,x2,y2=get_node_bounds(t)
    return min(abs(x-x1),abs(x-x2),abs(y-y1),abs(y-y2))<1e-6
def geometry():return [(s,t,route_orthogonal_connector(s,t,sa,ta)) for s,t,sa,ta in EDGES]
def esc(s):return s.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')

def render_svg(paths):
    o=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<defs><marker id="arr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#31556F"/></marker></defs>','<rect width="100%" height="100%" fill="white"/>',f'<text x="550" y="34" text-anchor="middle" font-family="{SVG_FAMILY}" font-size="28" font-weight="700" fill="#142936">Cohort eligibility and analysis populations</text>','<rect x="25" y="62" width="1050" height="635" rx="15" fill="none" stroke="#6B7D88" stroke-width="2"/>','<rect x="25" y="725" width="1050" height="570" rx="15" fill="none" stroke="#6B7D88" stroke-width="2"/>',f'<text x="50" y="94" font-family="{SVG_FAMILY}" font-size="23" font-weight="700" fill="#31556F">A. Primary cohort and marker-specific models</text>',f'<text x="50" y="758" font-family="{SVG_FAMILY}" font-size="23" font-weight="700" fill="#31556F">B. Additional overlapping analysis populations</text>']
    for _,_,pts in paths:o.append('<path d="M '+' L '.join(f'{x},{y}' for x,y in pts)+'" fill="none" stroke="#31556F" stroke-width="3" marker-end="url(#arr)"/>')
    for n,(x,y,w,h,lines,k) in NODES.items():
        o.append(f'<rect id="{n}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{COLORS[k]}" stroke="#31556F" stroke-width="2"/>')
        gap=27;start=y+h/2-(len(lines)-1)*gap/2+7
        for i,line in enumerate(lines):
            size=22 if i==0 else 19;o.append(f'<text x="{x+w/2}" y="{start+i*gap}" text-anchor="middle" font-family="{SVG_FAMILY}" font-size="{size}" font-weight="{700 if i==0 else 400}" fill="#142936">{esc(line)}</text>')
    o += [f'<text x="550" y="685" text-anchor="middle" font-family="{SVG_FAMILY}" font-size="19" fill="#31556F">Marker-specific complete-case populations overlap.</text>','</svg>']
    (HERE/'Figure_1_R2_3.svg').write_text('\n'.join(o),encoding='utf-8')

def font(sz,bold=False):return ImageFont.truetype(str(BOLD if bold else REG),sz)
def ct(d,x,y,s,f,c):
    b=d.textbbox((0,0),s,font=f);d.text((x-(b[2]-b[0])/2,y-(b[3]-b[1])/2),s,font=f,fill=c)
def arrow(d,pts,sc):
    q=[(int(x*sc),int(y*sc)) for x,y in pts];d.line(q,fill=COLORS['stroke'],width=int(3*sc),joint='curve');x1,y1=q[-2];x2,y2=q[-1];a=math.atan2(y2-y1,x2-x1);L=12*sc;d.polygon([(x2,y2),(x2-L*math.cos(a-.45),y2-L*math.sin(a-.45)),(x2-L*math.cos(a+.45),y2-L*math.sin(a+.45))],fill=COLORS['stroke'])
def render_png(paths):
    sc=6;im=Image.new('RGB',(W*sc,H*sc),'white');d=ImageDraw.Draw(im);ct(d,550*sc,34*sc,'Cohort eligibility and analysis populations',font(28*sc,True),COLORS['text'])
    for box in [(25,62,1075,697),(25,725,1075,1295)]:d.rounded_rectangle(tuple(v*sc for v in box),radius=15*sc,outline=COLORS['panel'],width=2*sc)
    d.text((50*sc,73*sc),'A. Primary cohort and marker-specific models',font=font(23*sc,True),fill=COLORS['stroke']);d.text((50*sc,737*sc),'B. Additional overlapping analysis populations',font=font(23*sc,True),fill=COLORS['stroke'])
    for _,_,p in paths:arrow(d,p,sc)
    for _,(x,y,w,h,lines,k) in NODES.items():
        d.rounded_rectangle((x*sc,y*sc,(x+w)*sc,(y+h)*sc),radius=10*sc,fill=COLORS[k],outline=COLORS['stroke'],width=2*sc);gap=27;start=y+h/2-(len(lines)-1)*gap/2
        for i,line in enumerate(lines):ct(d,(x+w/2)*sc,(start+i*gap)*sc,line,font((22 if i==0 else 19)*sc,i==0),COLORS['text'])
    ct(d,550*sc,685*sc,'Marker-specific complete-case populations overlap.',font(19*sc),COLORS['stroke']);im.save(HERE/'Figure_1_R2_3_600dpi.png',dpi=(600,600))

def render_pdf(paths):
    pdfmetrics.registerFont(TTFont('DV',str(REG)));pdfmetrics.registerFont(TTFont('DVB',str(BOLD)));c=canvas.Canvas(str(HERE/'Figure_1_R2_3.pdf'),pagesize=(W,H))
    def t(x,y,s,z,b=False,col=COLORS['text']):c.setFont('DVB' if b else 'DV',z);c.setFillColor(HexColor(col));c.drawCentredString(x,H-y,s)
    t(550,34,'Cohort eligibility and analysis populations',28,True);c.setStrokeColor(HexColor(COLORS['panel']));c.setLineWidth(2);c.roundRect(25,H-697,1050,635,15);c.roundRect(25,H-1295,1050,570,15);c.setFont('DVB',23);c.setFillColor(HexColor(COLORS['stroke']));c.drawString(50,H-94,'A. Primary cohort and marker-specific models');c.drawString(50,H-758,'B. Additional overlapping analysis populations')
    for _,_,pts in paths:
        c.setStrokeColor(HexColor(COLORS['stroke']));c.setLineWidth(3);p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1]);
        for x,y in pts[1:]:p.lineTo(x,H-y)
        c.drawPath(p);x1,y1=pts[-2];x2,y2=pts[-1];a=math.atan2(y2-y1,x2-x1);L=12;tri=[(x2,H-y2),(x2-L*math.cos(a-.45),H-(y2-L*math.sin(a-.45))),(x2-L*math.cos(a+.45),H-(y2-L*math.sin(a+.45)))];p=c.beginPath();p.moveTo(*tri[0]);p.lineTo(*tri[1]);p.lineTo(*tri[2]);p.close();c.setFillColor(HexColor(COLORS['stroke']));c.drawPath(p,fill=1,stroke=0)
    for _,(x,y,w,h,lines,k) in NODES.items():
        c.setFillColor(HexColor(COLORS[k]));c.setStrokeColor(HexColor(COLORS['stroke']));c.roundRect(x,H-y-h,w,h,10,fill=1,stroke=1);gap=27;start=y+h/2-(len(lines)-1)*gap/2+7
        for i,line in enumerate(lines):t(x+w/2,start+i*gap,line,22 if i==0 else 19,i==0)
    t(550,685,'Marker-specific complete-case populations overlap.',19,col=COLORS['stroke']);c.showPage();c.save()

def main():
    paths=geometry();issues=[]
    for s,t,p in paths:
        issues += [(s,t,x) for x in validate_connector_path(s,t,p)]
        if not validate_arrowhead_clearance(t,p):issues.append((s,t,'arrowhead clearance'))
    overlaps=validate_node_overlap()
    if overlaps or issues:raise RuntimeError({'overlaps':overlaps,'issues':issues})
    render_svg(paths);render_png(paths);render_pdf(paths)
    print({'canvas':[W,H],'png':[W*6,H*6],'regular_font':str(REG),'bold_font':str(BOLD),'overlaps':overlaps,'connector_issues':issues})
if __name__=='__main__':main()
