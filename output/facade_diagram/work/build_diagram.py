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
W,H=1140,1000
blue,orange,purple,gray='#2874AD','#C47B24','#8056A5','#7B8793'
bf,of,pf,gf='#EBF4FB','#FFF3E2','#F4EEF9','#F0F2F4'
pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold','C:/Windows/Fonts/arialbd.ttf'))
mx=E.Element('mxfile',host='app.diagrams.net',version='24.7.17')
dia=E.SubElement(mx,'diagram',id='facade',name='FACADE algorithm')
model=E.SubElement(dia,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10',math='0')
root=E.SubElement(model,'root'); E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
scale=180/25.4*72/W
c=canvas.Canvas(str(OUT/'facade_algorithm.pdf'),pagesize=(W*scale,H*scale));c.setTitle('FACADE: functional atom reuse');c.scale(scale,scale)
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

# Fixed grid: adaptation 20..270; matching 290..830; inference 850..1120.
for id,x,w,title in [('a',20,250,'(a) Task adaptation'),('b',290,540,'(b) Functional matching &amp; pool update'),('c',850,270,'(c) Task-aware inference')]:
    box('bg_'+id,x,15,w,925,'','#FAFBFC','none')
    text('title_'+id,x,20,w,45,title,20,True)
text('task',40,75,210,40,'Current task T<sub>t</sub>',20,True)
box('train',40,150,210,115,'Frozen ViT-B/16<br>Train temporary LoRA<br>+ task-specific head',gf,gray)
edge('task_train',[(145,116),(145,149)])
text('qv',40,280,210,65,'LoRA in each block’s<br>Q / V projections')
edge('train_split',[(145,346),(145,384)])
box('split',40,385,210,120,'Rank-one decomposition<br>ΔW = sBA = Σ<sub>i</sub> c<sub>i</sub><br>c<sub>i</sub> = s b<sub>i</sub> a<sub>i</sub><sup>T</sup>')
for i in range(3):box('atom_'+str(i),64+i*62,530,38,38,'c'+str(i+1),gf,gray,16,shape='ellipse')
text('repeat',40,590,210,100,'Repeat for each<br>injection location g<br>and each new atom u',18,True)
text('scale',40,710,210,50,'s = α / r',18)
text('probe_restriction',35,790,220,135,'Probe inputs:<br>measurement only<br>No gradient updates<br>No replay or inference',16)

box('probe',310,80,240,75,'Unified FIFO Probe Buffer<br>Observed training inputs','#FFFFFF',gray,16,True)
text('observed',310,160,240,50,'Collect probe activations<br>X<sub>t,g</sub> at location g',16)
box('shared_pool',580,80,230,55,'Shared pool S<sub>g</sub>',bf,blue,18,True)
box('candidate_pool',580,155,230,55,'Candidate pool C<sub>g</sub>',of,orange,18,True)
edge('probe_measure',[(430,211),(430,239)])
edge('shared_measure',[(811,107),(820,107),(820,225),(760,225),(760,239)],blue)
edge('candidate_measure',[(695,211),(695,239)],orange)
box('signature',310,240,500,165,'<b>Same current activations X<sub>t,g</sub></b><br>Recompute: new u + shared S<sub>g</sub> + candidate C<sub>g</sub><br>R<sub>t</sub>(u; g) = s(X<sub>t,g</sub> a<sub>u</sub>) b<sub>u</sub><sup>T</sup><br>z = [μ<sub>t</sub>(u; g), σ<sub>t</sub>(u; g)]<br>φ<sub>t</sub>(u; g) = z / max(‖z‖<sub>2</sub>, ε)','#ECF5F5','#488587',18)
edge('new_atom_measure',[(251,445),(280,445),(280,320),(309,320)])
text('stats',320,410,480,30,'μ: mean; σ: population std. over batch × tokens',16)
edge('signature_shared',[(425,441),(425,459)])
box('match_shared',315,460,220,100,'Shared match?<br>max κ<sub>t</sub> ≥ τ<sub>sh</sub>',bf,blue,18,shape='diamond')
edge('shared_yes',[(536,510),(584,510)],blue)
text('yes1',539,476,42,28,'Yes',16)
box('reuse',585,460,225,100,'<b>Reuse shared atom</b><br>Add to R<sub>t,g</sub><br>Discard new atom',bf,blue,18)
edge('shared_no',[(425,561),(425,609)])
text('no1',435,566,45,28,'No',16)
box('match_candidate',315,610,220,110,'Candidate match?<br>k &lt; t; max κ<sub>t</sub> ≥ τ<sub>cand</sub>',of,orange,16,shape='diamond')
edge('candidate_yes',[(536,665),(584,665)],orange)
text('yes2',539,631,42,28,'Yes',16)
box('promotion',585,595,225,150,'<b>Promote candidate v</b><br>v → S<sub>g</sub><br>Add v to R<sub>k,g</sub>, R<sub>t,g</sub><br>Remove source v<br>from P<sub>k,g</sub><br>Discard new atom',of,orange,18)
edge('candidate_no',[(425,721),(425,779)])
text('no2',435,734,45,28,'No',16)
box('private',315,780,495,65,'<b>Retain new atom in private pool P<sub>t,g</sub></b><br>Also register in C<sub>g</sub> for later-task confirmation',pf,purple,18)
text('cosine',310,865,260,60,'Same location g only<br>κ<sub>t</sub> = cos(φ<sub>t</sub>(u), φ<sub>t</sub>(v))',16)
# Compact routing sketch: two task routes reference one stored atom.
text('route_k',580,870,75,40,'R<sub>k,g</sub>',18)
text('route_t',735,870,75,40,'R<sub>t,g</sub>',18)
box('shared_atom',678,870,36,36,'v',bf,blue,18,shape='ellipse')
edge('ref_k',[(656,888),(677,888)],blue,True)
edge('ref_t',[(734,888),(715,888)],blue,True)
edge('promotion_sketch',[(811,710),(825,710),(825,855),(696,855),(696,869)],blue,True)

box('test',870,90,230,65,'Test input x<br>+ known task ID t')
edge('test_select',[(985,156),(985,199)])
box('select',870,200,230,90,'Select task head,<br>route R<sub>t,g</sub> and<br>private pool P<sub>t,g</sub>')
edge('select_library',[(985,291),(985,329)])
box('infer_shared',870,330,230,65,'Routed shared atoms<br>R<sub>t,g</sub> selects from S<sub>g</sub>',bf,blue)
box('infer_private',870,415,230,65,'Retained private atoms<br>P<sub>t,g</sub>',pf,purple)
edge('shared_compute',[(1101,362),(1110,362),(1110,510),(1030,510),(1030,539)],blue)
edge('private_compute',[(945,481),(945,539)],purple)
box('compute',870,540,230,90,'Frozen ViT-B/16<br>+ selected residuals<br>at each location g',gf,gray)
edge('compute_head',[(985,631),(985,669)])
box('head',870,670,230,55,'Task-specific head')
edge('head_pred',[(985,726),(985,764)])
text('prediction',870,765,230,45,'Prediction',20,True)
text('count',860,835,250,90,'Components =<br>Σ<sub>g</sub> |S<sub>g</sub>| + Σ<sub>t</sub> Σ<sub>g</sub> |P<sub>t,g</sub>|<br>Deployment library<br>for all learned tasks',16)
edge('legend_flow',[(40,965),(95,965)])
text('legend_flow_label',100,946,230,38,'Processing / measurement',16)
edge('legend_update',[(350,965),(405,965)],blue,True)
text('legend_update_label',410,946,190,38,'Pool / route update',16)
text('training_boundary',620,946,490,38,'(a–b) Training stage     |     (c) Inference',16)
E.indent(mx);E.ElementTree(mx).write(OUT/'facade_algorithm.drawio',encoding='utf-8',xml_declaration=True)
c.showPage();c.save()
print('Editable XML and vector PDF generated; width = 180 mm')

