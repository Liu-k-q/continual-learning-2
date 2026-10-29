from pathlib import Path
import xml.etree.ElementTree as E
import math
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor

OUT=Path(__file__).resolve().parents[1]
W,H=1600,1000
blue,orange,purple,gray='#2874AD','#C47B24','#8056A5','#7B8793'
bf,of,pf,gf='#EBF4FB','#FFF3E2','#F4EEF9','#F0F2F4'
pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/simhei.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold','C:/Windows/Fonts/simhei.ttf'))
mx=E.Element('mxfile',host='app.diagrams.net',version='24.7.17')
dia=E.SubElement(mx,'diagram',id='facade',name='FACADE algorithm')
model=E.SubElement(dia,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10',math='0')
root=E.SubElement(model,'root'); E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
scale=1
c=canvas.Canvas(str(OUT/'facade_visual.pdf'),pagesize=(W*scale,H*scale));c.setTitle('FACADE: functional atom reuse');c.scale(scale,scale)
records=[]
def box(id,x,y,w,h,label,fill='#FFFFFF',stroke=gray,fs=18,bold=False,shape='box',dash=False):
    style=f'rounded=0;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontFamily=SimHei;fontSize={fs};fontStyle={1 if bold else 0};fontColor=#202C38;align=center;verticalAlign=middle;spacing=5;'
    if shape=='diamond':style+='shape=rhombus;'
    if shape=='ellipse':style+='shape=ellipse;'
    if dash:style+='dashed=1;'
    cell=E.SubElement(root,'mxCell',id=id,value=label,style=style,vertex='1',parent='1');E.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    if fill!='none':c.setFillColor(HexColor(fill))
    if stroke!='none':c.setStrokeColor(HexColor(stroke))
    c.setLineWidth(1.3);c.setDash([5,4] if dash else [])
    if shape=='diamond':
        p=c.beginPath();p.moveTo(x+w/2,H-y);p.lineTo(x+w,H-y-h/2);p.lineTo(x+w/2,H-y-h);p.lineTo(x,H-y-h/2);p.close();c.drawPath(p,stroke=stroke!='none',fill=fill!='none')
    elif shape=='ellipse':c.ellipse(x,H-y-h,x+w,H-y,stroke=stroke!='none',fill=fill!='none')
    else:c.rect(x,H-y-h,w,h,stroke=stroke!='none',fill=fill!='none')
    if label:
        st=ParagraphStyle(id,fontName='Arial-Bold' if bold else 'Arial',fontSize=fs,leading=fs+5,alignment=1,textColor=HexColor('#202C38'))
        render_label=label.replace('<br>','<br/>').replace('<sub>', '<sub rise="4" size="12">').replace('<sup>', '<super rise="6" size="12">').replace('</sup>', '</super>')
        p=Paragraph(render_label,st);pw,ph=p.wrap(w-12,h)
        while ph>h-4:
            fs-=0.5
            st.fontSize=fs; st.leading=fs+4
            p=Paragraph(render_label,st);pw,ph=p.wrap(w-12,h)
        cell.set('style',cell.get('style')+f'fontSize={fs};')
        p.drawOn(c,x+6,H-y-(h+ph)/2)
    records.append((id,x,y,w,h))
def text(id,x,y,w,h,label,fs=18,bold=False):box(id,x,y,w,h,label,'none','none',fs,bold)
def edge(id,pts,color='#4A5866',dash=False,arrow=True):
    st=f'edgeStyle=none;html=1;strokeColor={color};strokeWidth=1.5;endArrow={"block" if arrow else "none"};endFill=1;endSize=6;'+('dashed=1;dashPattern=5 4;' if dash else '')
    el=E.SubElement(root,'mxCell',id=id,style=st,edge='1',parent='1');g=E.SubElement(el,'mxGeometry',relative='1',attrib={'as':'geometry'})
    for tag,pt in [('sourcePoint',pts[0]),('targetPoint',pts[-1])]:E.SubElement(g,'mxPoint',x=str(pt[0]),y=str(pt[1]),attrib={'as':tag})
    if len(pts)>2:
        arr=E.SubElement(g,'Array',attrib={'as':'points'})
        for x,y in pts[1:-1]:E.SubElement(arr,'mxPoint',x=str(x),y=str(y))
    c.setStrokeColor(HexColor(color));c.setFillColor(HexColor(color));c.setLineWidth(1.5);c.setDash([5,4] if dash else [])
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    c.drawPath(p)
    if arrow:
        x,y=pts[-1];a=math.atan2(y-pts[-2][1],x-pts[-2][0]);p=c.beginPath();p.moveTo(x,H-y)
        for d in [-.45,.45]:p.lineTo(x-8*math.cos(a+d),H-(y-8*math.sin(a+d)))
        p.close();c.drawPath(p,fill=1,stroke=0)


def t(id,x,y,w,h,s,fs=20):text(id,x,y,w,h,s,fs)
def b(id,x,y,w,h,s='',fill='#FFFFFF',stroke='#BBC9D5',fs=20,shape='box'):box(id,x,y,w,h,s,fill,stroke,fs,shape=shape)
def a(id,pts,color='#63758A',dash=False):edge(id,pts,color,dash)
def dot(id,x,y,col,label='',sz=40):b(id,x,y,sz,sz,label,col,col,18,'ellipse')
def matrix(id,x,y,rows,cols,col,cell=15):
 for i in range(rows):
  for j in range(cols):b(f'{id}_{i}_{j}',x+j*cell,y+i*cell,cell-2,cell-2,'',col,'none')
def atom(id,x,y,col,label):
 dot(id,x,y,col,label,46)
 matrix(id+'a',x+58,y+8,1,4,col,11)
 matrix(id+'b',x+110,y-1,3,1,col,11)
def frame(id,x,y,col):
 b(id,x,y,76,62,'','#FFFFFF',col)
 edge(id+'table',[(x+8,y+40),(x+67,y+40)],col,arrow=False)
 b(id+'obj',x+30,y+15,18,24,'',col,col)
 edge(id+'hand',[(x+8,y+55),(x+22,y+32),(x+32,y+28)],'#B78570',arrow=False)
def title(id,x,w,num,s,col):
 dot(id+'num',x,126,col,num,32);text(id+'ttl',x+40,120,w-40,42,s,24,True)

b('page',0,0,1600,1000,'','#FFFFFF','none')
text('main',40,22,1490,48,'FACADE  |  把跨任务的重复功能，只存一次',34,True)
t('sub',40,75,1490,30,'临时 LoRA → 功能原子 → 响应指纹 → 共享复用 / 候选确认 / 私有保留',21)
for id,x,w,fill in [('trainbg',30,325,'#F1F6FC'),('atombg',380,320,'#FFF6EA'),('sigbg',725,410,'#F3F0FB'),('inferbg',1180,390,'#ECF7F3')]:b(id,x,115,w,340 if id!='inferbg' else 805,'',fill,'none')
title('one',50,285,'1','学习新任务',blue)
title('two',400,280,'2','拆成 rank-one 原子',orange)
title('three',745,370,'3','在同一输入下测响应',purple)
title('four',1200,350,'5','按任务调用', '#23896F')
for i in range(3):frame('view'+str(i),52+94*i,185,['#7294B7','#91AC92','#BDA083'][i])
t('stream',55,250,280,28,'第一视角任务流  T1 → T2 → ...',18)
b('vit',65,310,255,52,'冻结 ViT-B/16', '#DCE8F4',blue,22)
for i in range(4):b('block'+str(i),83+i*56,373,43,32,'Q/V','#FFFFFF',blue,16)
b('lora',93,282,200,26,'训练临时 LoRA + 任务头','#FFDFB5',orange,16)
t('learnnote',55,416,280,24,'主干不更新，只训练轻量增量',17)
a('toatom',[(356,330),(379,330)],orange)
matrix('B',421,200,5,2,'#E6A75B',16);t('Btag',418,285,38,28,'B',22)
t('times',462,224,28,32,'×',28);matrix('A',506,224,2,5,'#E6A75B',16);t('Atag',524,270,38,28,'A',22)
t('equal',605,224,60,32,'= Σ',27)
for i,col in enumerate(['#E7A047','#728FC6','#A58AC8']):
 dot('rank'+str(i),423+i*77,337,col,'c'+str(i+1),48)
t('atomcaption',404,396,275,40,'每个圆点 = 一个可独立复用的增量',17)
a('tosig',[(701,330),(724,330)],purple)
b('fifo',750,185,360,45,'FIFO 探针：已观察的训练输入','#E5DDF4',purple,20)
t('sameX',750,238,360,28,'同一位置 g · 同一组当前激活 X',18)
for j,col in enumerate([orange,blue,'#8D73B3']):
 y=282+j*46
 dot('sigatom'+str(j),755,y,col,'',24)
 pts=[(793+k*11,y+14-9*math.sin(k*.8+j*.15)) for k in range(12)]
 edge('curve'+str(j),pts,col,arrow=False)
 a('stat'+str(j),[(923,y+13),(949,y+13)],col)
 for k in range(6):b(f'finger{j}_{k}',965+k*22,y+1,18,24,'',col if k%3!=2 else '#DED9E8','none')
t('fingerlegend',747,419,365,22,'响应曲线 → 均值 / 标准差 → 归一化指纹',17)
# All compared atoms are remeasured; stated in accompanying notes.

text('matchtitle',45,512,1070,38,'4  功能匹配与原子库更新',26,True)
a('sigdown',[(930,456),(930,483),(210,483),(210,567)],purple)
t('matchrule',345,490,480,24,'只在同一 Q/V 注入位置比较余弦相似度',17)
b('shdec',95,568,230,85,'共享库匹配？<br>≥ τsh', '#E7F1FC',blue,21,'diamond')
b('canddec',466,568,230,85,'候选库匹配？<br>≥ τcand', '#FFF0DC',orange,21,'diamond')
b('priv',850,579,230,64,'新原子暂不共享','#F1E9F9',purple,21)
a('no1',[(326,610),(465,610)]);t('no1txt',346,573,100,28,'未命中',18)
a('no2',[(697,610),(849,610)]);t('no2txt',718,573,110,28,'未命中',18)
for id,x,col in [('sh',210,blue),('ca',581,orange),('pr',965,purple)]:a(id+'down',[(x,654),(x,702)],col)
t('yes1',220,662,85,25,'命中',18);t('yes2',591,662,85,25,'后续任务命中',17)
for id,x,col,fill in [('shout',55,blue,'#EDF5FD'),('caout',415,orange,'#FFF5E7'),('prout',795,purple,'#F4EFFA')]:b(id,x,705,330,192,'',fill,'none')
text('reuse',70,715,300,30,'直接复用已有共享原子',22,True)
b('tasknew',75,768,70,44,'任务 t','#FFFFFF',blue,18);dot('onecopy',224,765,blue,'v',48)
a('refnew',[(146,790),(223,790)],blue)
t('refnote',70,833,300,48,'新增任务引用<br>不另存当前新原子',18)
text('promote',430,715,300,30,'候选晋升：跨任务再次确认',22,True)
b('oldtask',433,770,70,42,'任务 k','#FFFFFF',orange,18);b('newtask',655,770,70,42,'任务 t','#FFFFFF',orange,18)
dot('promoted',559,766,blue,'v',50)
a('oldref',[(504,791),(558,791)],blue);a('newref',[(654,791),(610,791)],blue)
t('promotenote',430,833,300,48,'保留既有候选 v，转为共享<br>替换源任务私有项；k < t',18)
text('retain',810,715,300,30,'保留个性，等待未来确认',22,True)
b('privatepool',811,769,124,44,'私有库 P(t)','#E9DCF5',purple,19)
b('candidatepool',975,769,125,44,'候选库 C','#FFE5BC',orange,19)
edge('register1',[(965,701),(965,752),(873,752),(873,768)],purple)
edge('register2',[(965,752),(1037,752),(1037,768)],orange)
t('retainnote',810,833,300,48,'同一新原子登记于两处<br>候选库仅用于训练阶段',18)

b('taskid',1210,185,330,46,'测试图像 + 已知任务 ID','#FFFFFF','#23896F',21)
a('idroute',[(1375,232),(1375,269)],'#23896F')
b('route',1210,270,330,50,'读取任务路由 R(t)','#D9EEE5','#23896F',22)
a('routesh',[(1285,321),(1285,365)],blue);a('routepr',[(1460,321),(1460,365)],purple)
t('shtxt',1204,365,160,30,'选中的共享原子',18);t('prtxt',1387,365,160,30,'保留的私有原子',18)
for i in range(2):dot('sdeploy'+str(i),1232+i*56,410,blue,'',38)
dot('pdeploy',1440,410,purple,'',38)
t('plus',1350,410,44,40,'+',32)
a('merge1',[(1278,450),(1278,485),(1375,485)],blue)
a('merge2',[(1460,450),(1460,485),(1375,485)],purple)
a('mergetovit',[(1375,486),(1375,530)],'#23896F')
b('deployvit',1210,531,330,62,'冻结主干 + 选中原子','#FFFFFF','#23896F',23)
a('tohead',[(1375,594),(1375,630)],'#23896F')
b('head',1250,631,250,46,'对应任务分类头','#D9EEE5','#23896F',22)
a('pred',[(1375,678),(1375,711)],'#23896F')
for i,h in enumerate([28,53,84,39]):b('bar'+str(i),1300+i*40,809-h,25,h,'','#23896F','none')
t('predtext',1230,822,290,30,'输出视觉类别',23)
t('infernote',1202,871,345,30,'部署仅需共享库 + 私有库',19)
edge('sep',[(40,935),(1560,935)],'#D8E0E7',arrow=False)
t('footer',40,946,1520,32,'原子 / 曲线均为机制示意  ·  探针只测响应，不做回放训练  ·  候选库不参与推理  ·  依据论文 III.A–D、IV.A',17)
E.indent(mx);E.ElementTree(mx).write(OUT/'facade_visual.drawio',encoding='utf-8',xml_declaration=True)
c.showPage();c.save()
print('Generated visual diagram')

