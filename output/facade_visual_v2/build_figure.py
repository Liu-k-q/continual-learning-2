from pathlib import Path
import xml.etree.ElementTree as E
import math
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor

OUT=Path(__file__).resolve().parent
W,H=1800,1270
blue,orange,purple,gray='#2874AD','#C47B24','#8056A5','#7B8793'
bf,of,pf,gf='#EBF4FB','#FFF3E2','#F4EEF9','#F0F2F4'
pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold','C:/Windows/Fonts/arialbd.ttf'))
mx=E.Element('mxfile',host='app.diagrams.net',version='24.7.17')
dia=E.SubElement(mx,'diagram',id='facade',name='FACADE algorithm')
model=E.SubElement(dia,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10',math='0')
root=E.SubElement(model,'root'); E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
scale=1
c=canvas.Canvas(str(OUT/'facade_visual.pdf'),pagesize=(W*scale,H*scale));c.setTitle('FACADE: functional atom reuse');c.scale(scale,scale)
records=[]
def box(id,x,y,w,h,label,fill='#FFFFFF',stroke=gray,fs=18,bold=False,shape='box',dash=False):
    style=f'rounded=0;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontFamily=Arial;fontSize={fs};fontStyle={1 if bold else 0};fontColor=#202C38;align=center;verticalAlign=middle;spacing=5;'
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
        assert ph<=h-4,(id,ph,h)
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

# All shapes and routes below are editable primitives.
ink='#243746'; teal='#238B85'; tf='#E8F6F3'
def t(id,x,y,w,label,fs=18,b=False,h=40): text(id,x,y,w,h,label,fs,b)
def line(id,pts,col=gray,dash=False,arrow=False): edge(id,pts,col,dash,arrow)
def atom(id,x,y,label,col=teal,fill=tf,w=64):
    box(id,x,y,w,44,label,fill,col,17,True)
    line(id+'_stripe',[(x+6,y+7),(x+6,y+37)],col)
def thumb(id,x,y,label,current=False,w=105,h=69):
    box(id,x,y,w,h,'','#F4F7F9',teal if current else '#AAB7C1')
    # Schematic first-person room: perspective floor, window and tabletop.
    line(id+'floor',[(x+1,y+h-15),(x+w*.35,y+h*.56),(x+w*.65,y+h*.56),(x+w-1,y+h-15)],'#AAB7C1')
    box(id+'window',x+12,y+12,24,21,'','#DCE8EF','#AAB7C1')
    box(id+'table',x+w*.48,y+h*.48,w*.35,9,'','#CBD9DF','#8FA1AB')
    line(id+'leg',[(x+w*.57,y+h*.48+9),(x+w*.57,y+h-10)],'#8FA1AB')
    if label:t(id+'label',x,y+h+4,w,label,17,current)
def matrix(id,x,y,rows,cols,size=14,highlight=None,col=teal):
    for i in range(rows):
        for j in range(cols):
            hi=highlight and (highlight[0]=='col' and j==highlight[1] or highlight[0]=='row' and i==highlight[1])
            box(f'{id}_{i}_{j}',x+j*size,y+i*size,size-1,size-1,'',col if hi else '#E8EDF0','none')
def strip(id,x,y,vals,col=teal,unit=15):
    for i,v in enumerate(vals):
        # Explicit schematic intensity levels, not measured values.
        base=tuple(int(col[k:k+2],16) for k in (1,3,5)); rgb=tuple(int(255*(1-v)+a*v) for a in base)
        box(id+str(i),x+i*unit,y,unit-1,17,'','#%02x%02x%02x'%rgb,'none')
def pool(id,x,y,w,h,title,col,fill):
    box(id+'bg',x,y,w,h,'',fill,'none')
    line(id+'rim',[(x,y+40),(x,y+h),(x+w,y+h),(x+w,y+40)],col)
    t(id+'title',x+8,y+4,w-16,title,21,True)
def lock(id,x,y):
    box(id+'arch',x+5,y,16,19,'','none',gray,shape='ellipse')
    box(id+'body',x,y+10,26,20,'',gf,gray)
    line(id+'key',[(x+13,y+17),(x+13,y+23)],gray)
# Typography + unboxed panel headings.
t('title',35,18,1730,'FACADE  |  Functional atom reuse across continual visual tasks',29,True,46)
t('subtitle',35,67,1730,'Adapt  →  Decompose  →  Compare on unified probes  →  Reuse by task references',19)
for id,x,y,w,label in [('a',35,120,505,'a   Continual task adaptation'),('b',595,120,520,'b   Rank-one atom construction'),('c',1160,120,605,'c   Task-aware inference')]:t(id,x,y,w,label,23,True)
# a: Task sequence.
for i,(x,lab) in enumerate([(45,'Task 1'),(175,'Task 2'),(430,'Task t')]):thumb('task'+str(i),x,170,lab,i==2)
t('ellipsis',310,190,70,'…',28)
line('time',[(50,289),(535,289)],gray,arrow=True);t('timelabel',180,290,200,'Sequential arrival',15)
t('schematicviews',45,322,490,'Schematic ego-view thumbnails',15)
line('current_to_backbone',[(536,205),(552,205),(552,367),(90,367),(90,383)],teal,arrow=True)
# Backbone stack.
for i in range(4):box('block'+str(i),58+i*85,384,67,67,'Block<br>'+str(i+1),gf,gray,15)
line('backflow',[(45,417),(57,417)],gray,arrow=True)
for i in range(3):line('between'+str(i),[(126+i*85,417),(142+i*85,417)],gray,arrow=True)
box('head',430,395,86,45,'Head t',tf,teal,17,True)
line('tohead',[(381,417),(429,417)],gray,arrow=True)
lock('frozen',70,469);t('backlabel',102,470,240,'Frozen ViT-B/16',18,True)
# Projection detail connected with magnification guides.
line('zoom1',[(228,453),(190,542)],gray,True)
line('zoom2',[(295,453),(510,542)],gray,True)
t('qvtitle',65,535,450,'Q / V projection  ·  location g',19,True)
line('input_detail',[(70,635),(129,635)],gray,arrow=True)
box('baseW',130,611,110,48,'W frozen',gf,gray,17)
line('baseout',[(241,635),(374,635)],gray,arrow=True)
box('loraA',130,693,65,43,'A',tf,teal,19,True);box('loraB',265,693,65,43,'B',tf,teal,19,True)
line('sidein',[(100,635),(100,714),(129,714)],teal,arrow=True)
line('ab',[(196,714),(264,714)],teal,arrow=True)
line('sideout',[(331,714),(388,714),(388,649)],teal,arrow=True)
box('sumadapt',375,622,26,26,'+', '#FFFFFF',gray,17,shape='ellipse')
t('loralabel',130,748,235,'Train temporary LoRA',17)
box('legendf',62,803,22,18,'',gf,gray);t('legendft',90,796,130,'Frozen',16)
box('legendt',260,803,22,18,'',tf,teal);t('legendtt',288,796,190,'Trainable',16)
# b: Factor matrices and outer-product witness.
t('Blabel',610,163,78,'B',23,True);t('Alabel',780,163,92,'A',23,True);t('Dwlabel',968,163,125,'ΔW = sBA',21,True)
matrix('Bmat',620,210,7,4,17,('col',1));t('times',706,238,55,'×',27)
matrix('Amat',780,210,4,7,17,('row',1));t('equals',908,238,45,'=',25)
matrix('Dmat',973,210,7,7,17)
line('BtoCol',[(646,331),(646,368)],teal,arrow=True)
line('AtoRow',[(840,280),(840,368)],teal,arrow=True)
matrix('col',638,380,6,1,12,('col',0));t('outertimes',672,398,45,'×',25)
matrix('row',731,405,1,6,12,('row',0));t('outerequals',820,398,40,'=',25)
atom('rankone',884,390,'c<sub>2</sub>',w=80)
t('ranklabel',880,442,166,'Rank-one atom',17)
t('outerformula',618,476,480,'cᵢ = s bᵢ aᵢᵀ     ·     s = α / r',22)
for i,(x,lab) in enumerate([(610,'c<sub>1</sub>'),(743,'c<sub>2</sub>'),(1005,'c<sub>r</sub>')]):atom('decatom'+str(i),x,552,lab,teal if i==1 else gray,tf if i==1 else gf)
for i,x in enumerate([690,824,946]):t('plus'+str(i),x,557,40,'+',22)
t('dotsatom',877,557,45,'…',23)
t('sumformula',650,625,420,'ΔW = c<sub>1</sub> + c<sub>2</sub> + … + c<sub>r</sub>',23,True)
t('colornote',605,685,495,'Color tracks a column, row and atom.',16)
t('nosemantics',605,719,495,'No predefined semantic experts.',16)
# Stage transition is conveyed by panel order; keep response labels unobstructed.
t('atomfeed',850,590,245,'To probe matching',16)
# c: Inference, explicitly provided task ID.
thumb('testinput',1178,172,'Input x',False,90,62)
box('idtask',1330,182,130,42,'Task ID t', '#FFFFFF',gray,18,True)
line('idselect',[(1395,225),(1395,270)],gray,arrow=True)
t('selectlabel',1270,271,400,'Select route + head t',20,True)
# abstract route card
box('route',1255,328,390,51,'Route t  →  {S07, P:t:04}', '#FFFFFF',gray,19,True)
line('toroutedshared',[(1340,380),(1340,407),(1285,407),(1285,437)],blue,arrow=True)
line('toroutedprivate',[(1560,380),(1560,407),(1590,407),(1590,437)],purple,arrow=True)
atom('infshared',1245,438,'S07',blue,bf,80);atom('infprivate',1550,438,'P:t:04',purple,pf,96)
t('plusinf',1418,445,65,'+',25)
line('shsum',[(1285,483),(1285,530),(1417,530)],blue,arrow=True)
line('prsum',[(1598,483),(1598,530),(1460,530)],purple,arrow=True)
box('sum_inf',1419,514,39,34,'Σ','#FFFFFF',gray,20,shape='ellipse')
t('selectedresidual',1250,566,425,'Selected residual at location g',17)
for i in range(3):box('infblock'+str(i),1250+i*92,626,72,56,'Block',gf,gray,16)
line('inputinf',[(1223,266),(1223,654),(1249,654)],gray,arrow=True)
line('atom_inject',[(1438,599),(1438,625)],teal,arrow=True)
for i in range(2):line('infconnect'+str(i),[(1323+i*92,654),(1341+i*92,654)],gray,arrow=True)
box('infhead',1558,632,112,44,'Head t',tf,teal,18)
line('infheadedge',[(1507,654),(1557,654)],gray,arrow=True)
line('pred',[(1671,654),(1720,654)],gray,arrow=True)
t('prediction',1590,700,160,'Prediction',19,True)
t('inferformula',1175,752,580,'ΔW<sub>t,g</sub> = Σ routed shared + Σ private',21)
t('infnote',1175,796,580,'Candidate cache and probes: training only',16)
# Shared lower section: response fingerprints and decision/pools, no enclosing method box.
line('sectionrule',[(35,878),(1765,878)],'#CFD8DF')
t('dtitle',35,895,750,'d   Unified probes → functional signatures',23,True)
t('etitle',1040,895,725,'e   Match → reference, promote or retain',23,True)
# FIFO at left, with actual image queue.
t('fifo',35,943,330,'FIFO probe buffer',20,True)
for i in range(3):thumb('probe'+str(i),84+i*71,996,'',False,60,43)
line('enqueue',[(37,1017),(82,1017)],gray,arrow=True);t('enqueueLab',27,1046,80,'In',15)
line('dequeue',[(287,1017),(326,1017)],gray,arrow=True);t('dequeueLab',275,1046,80,'Out',15)
t('measureonly',35,1101,285,'Observed inputs only',16)
# One common X and a single fanout bus to all three atom classes.
box('Xcommon',350,980,135,76,'Same current<br>X<sub>t,g</sub>',tf,teal,19,True)
line('probeX',[(327,1017),(349,1017)],gray,arrow=True)
line('Xbus',[(486,1017),(509,1017),(509,954),(509,1158)],teal)
for i,(lab,col,vals) in enumerate([('New u',teal,[.2,.6,.85,.5,.2,.5]),('Shared v',blue,[.75,.3,.1,.65,.85,.25]),('Candidate q',orange,[.22,.58,.8,.52,.22,.48])]):
    yy=949+i*91
    line('fan'+str(i),[(509,yy+22),(535,yy+22)],teal,arrow=True)
    atom('responseatom'+str(i),536,yy,lab,col,tf if i==0 else bf if i==1 else of,113)
    line('responsearrow'+str(i),[(650,yy+22),(673,yy+22)],col,arrow=True)
    # residual response as a small polyline, distinct from signature strip.
    line('axis'+str(i),[(681,yy+35),(757,yy+35)],'#BFCBD2')
    line('curve'+str(i),[(681+j*14, yy+35-v*29) for j,v in enumerate(vals)],col)
    strip('mu'+str(i),785,yy+10,vals[:3],col,13);strip('sd'+str(i),832,yy+10,vals[3:],col,13)
    line('norm'+str(i),[(875,yy+22),(901,yy+22)],col,arrow=True)
    strip('sig'+str(i),909,yy+10,vals,col,13)
t('resplabel',668,917,105,'Response',15)
t('mulabel',779,917,46,'μ',17);t('sdlabel',825,917,46,'σ',17);t('siglabel',893,917,100,'Normalize',15)
t('cosinelabel',615,1227,380,'Compare signatures: cosine similarity',17,True)
t('schematicnote',35,1187,445,'All curves / strip intensities are schematic.',15)
t('statsnote',35,1218,475,'μ, σ: batch × tokens; population std.',15)
# decision nodes left of pools (compact but genuine branching).
box('decisionS',1042,961,166,71,'Shared<br>match?',bf,blue,17,shape='diamond')
box('decisionC',1042,1070,166,71,'Candidate<br>match?',of,orange,17,shape='diamond')
line('decisioninput',[(995,971),(1020,971),(1020,996),(1041,996)],gray,arrow=True)
line('noS',[(1125,1033),(1125,1069)],gray,arrow=True);t('noSL',1130,1035,50,'No',15)
line('yesS',[(1209,996),(1240,996),(1240,961),(1359,961)],blue,arrow=True);t('yesSL',1214,927,50,'Yes',15)
line('yesC',[(1209,1105),(1238,1105),(1238,1026),(1359,1026)],orange,arrow=True);t('yesCL',1243,1031,112,'Promote q',16,True)
t('yesCL2',1212,1109,45,'Yes',15)
# three open pool containers.
pool('Shared',1360,938,390,140,'Shared pool',blue,bf)
atom('S07',1450,986,'S07',blue,'#FFFFFF',80)
t('reuse',1550,986,186,'t → existing S07',16)
t('confirmed',1370,1041,370,'Confirmed reusable atom',16)
pool('Candidate',1360,1107,185,111,'Candidate pool',orange,of)
atom('candID',1411,1156,'N12',orange,'#FFFFFF',70)
pool('Private',1570,1107,180,111,'Private pool',purple,pf)
atom('privID',1620,1156,'N12',purple,'#FFFFFF',70)
t('taskgroup',1580,1220,160,'Task t',15)
# no/no branch writes private + candidate registration.
line('noC',[(1125,1142),(1125,1196),(1359,1196)],gray,arrow=True)
t('noCL',1132,1154,188,'No: retain + register',15)
line('sameid',[(1482,1178),(1619,1178)],purple,True,True)
t('sameidlab',1479,1225,170,'Same atom ID',15)
# Small reuse vignette above pool area, near matching: one shared entity, two task references.
# The shared pool's S07 is the sole depicted promoted weight.
t('vignettitle',600,756,500,'Candidate-confirmed reuse',18,True)
# Source private reference replaced, explicitly not co-deployed.
t('replacement',1355,1080,410,'k: P:k:07  →  S07  (replace reference)',16)
# companion route inset placed at otherwise free left base area
pool('routeexample',45,840,0,0,'',purple,pf) if False else None
# Record explanatory notes separately; keep the figure short-label only.

# Local cross-task route example: one shared weight, multiple references.
box('exampletaskk',600,804,92,37,'Task k','#FFFFFF',gray,16,True)
box('exampletaskt',1010,804,92,37,'Task t','#FFFFFF',teal,16,True)
atom('example_shared',808,804,'S07',blue,bf,72)
line('example_k_shared',[(693,822),(807,822)],blue,arrow=True)
line('example_t_shared',[(1009,822),(881,822)],blue,arrow=True)
box('example_k_private',704,845,88,30,'P:k:02',pf,purple,15)
box('example_t_private',920,845,88,30,'P:t:04',pf,purple,15)
line('example_k_priv',[(646,842),(646,864),(703,864)],purple,arrow=True)
line('example_t_priv',[(1056,842),(1056,864),(1009,864)],purple,arrow=True)

E.indent(mx); E.ElementTree(mx).write(OUT/'facade_visual.drawio',encoding='utf-8',xml_declaration=True)
c.showPage();c.save()
print('Generated editable drawio and vector PDF')

