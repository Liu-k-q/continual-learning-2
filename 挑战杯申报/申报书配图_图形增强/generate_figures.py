"""Editable scientific diagrams; all measurements are diagrammatic, not plotted data."""
from pathlib import Path
import xml.etree.ElementTree as E
from urllib.parse import quote

OUT=Path(__file__).resolve().parent
ICONS=Path(r'C:/Users/L/.codex/skills/scibox-diagram/assets/icons/tabler/outline')
NAVY='#243D5B';BLUE='#457DB2';TEAL='#258C83';PURPLE='#8266A8';AMBER='#BD8834';GRAY='#718096'
PALE_BLUE='#EDF4FB';PALE_TEAL='#EAF6F2';PALE_PURPLE='#F2EEF8';PALE_AMBER='#FFF5E4'

class Fig:
 def __init__(self,name,w,h):
  self.name=name
  self.mx=E.Element('mxfile',host='app.diagrams.net',version='24.7.17')
  dg=E.SubElement(self.mx,'diagram',id=name,name=name)
  m=E.SubElement(dg,'mxGraphModel',grid='0',page='1',pageScale='1',pageWidth=str(w),pageHeight=str(h),math='0',shadow='0')
  self.root=E.SubElement(m,'root');E.SubElement(self.root,'mxCell',id='0');E.SubElement(self.root,'mxCell',id='1',parent='0')
 def cell(self,id,value,x,y,w,h,style):
  c=E.SubElement(self.root,'mxCell',id=id,value=value.replace('\n','<br>'),style=style,vertex='1',parent='1')
  E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
 def shape(self,id,x,y,w,h,fill,shape='rectangle',stroke='none'):
  self.cell(id,'',x,y,w,h,f'shape={shape};rounded=1;arcSize=12;fillColor={fill};strokeColor={stroke};strokeWidth=1.7;')
 def text(self,id,text,x,y,w,h,fs=28,color=NAVY,bold=False,align='center'):
  self.cell(id,text,x,y,w,h,f'text;html=1;whiteSpace=wrap;fillColor=none;strokeColor=none;align={align};verticalAlign=middle;fontFamily=Microsoft YaHei;fontSize={fs};fontStyle={int(bold)};fontColor={color};spacing=0;')
 def icon(self,id,name,x,y,size,color=BLUE):
  svg=(ICONS/(name+'.svg')).read_text(encoding='utf-8').replace('currentColor',color)
  uri='data:image/svg+xml,'+quote(svg,safe='')
  self.cell(id,'',x,y,size,size,f'shape=image;html=1;imageAspect=1;image={uri};')
 def edge(self,id,points,color=BLUE,dashed=False,arrow=True):
  c=E.SubElement(self.root,'mxCell',id=id,value='',edge='1',parent='1',style=f'edgeStyle=none;html=1;strokeWidth=2;strokeColor={color};endArrow={"block" if arrow else "none"};endFill=1;endSize=7;'+('dashed=1;dashPattern=6 4;' if dashed else ''))
  g=E.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'})
  for key,pt in [('sourcePoint',points[0]),('targetPoint',points[-1])]:E.SubElement(g,'mxPoint',x=str(pt[0]),y=str(pt[1]),**{'as':key})
  if len(points)>2:
   a=E.SubElement(g,'Array',**{'as':'points'})
   for x,y in points[1:-1]:E.SubElement(a,'mxPoint',x=str(x),y=str(y))
 def atoms(self,id,x,y,colors,size=26,gap=13):
  for j,col in enumerate(colors):self.shape(id+str(j),x+j*(size+gap),y,size,size,col,'ellipse')
 def save(self):
  E.indent(self.mx);E.ElementTree(self.mx).write(OUT/(self.name+'.drawio'),encoding='utf-8',xml_declaration=True)

def architecture():
 f=Fig('图2_FACADE训练与部署总体框架',1200,1040)
 f.text('title','FACADE：从任务学习到功能原子复用',30,15,1140,48,34,bold=True)
 f.text('subtitle','训练后比较原子作用，部署时组合共享与私有权重',35,69,1130,34,24,GRAY)
 f.shape('training_bg',22,118,1156,674,PALE_BLUE)
 f.icon('training_ic','brain',44,133,35,BLUE)
 f.text('training_title','训练与原子管理',90,134,340,36,28,BLUE,True,'left')
 # Four pictorial cards on a fixed grid.
 for j,x in enumerate([45,335,625,915]):f.shape('card'+str(j),x,188,240,156,'#FFFFFF')
 f.icon('camera','camera',66,207,62,BLUE)
 f.icon('frame','photo',164,211,58,BLUE)
 f.text('input_title','新任务训练数据',54,286,222,40,28,bold=True)
 f.icon('backbone','brain',369,203,68,BLUE)
 f.icon('frozen','lock',470,218,40,BLUE)
 f.text('backbone_title','冻结主干 ViT-B/16',345,286,220,40,24,bold=True)
 # Native matrix tiles show the low-rank factors without inventing measured values.
 for j in range(4):
  f.shape('matrixA'+str(j),654+j*16,214,12,49,BLUE)
  f.shape('matrixB'+str(j),776,211+j*14,53,10,TEAL)
 f.text('multiply','×',730,216,30,40,28,GRAY)
 f.text('lora_title','训练临时 LoRA',635,286,220,40,28,bold=True)
 f.atoms('new_atom',944,226,[BLUE,TEAL,PURPLE,AMBER],32,13)
 f.text('atoms_title','拆分功能原子',925,286,220,40,28,bold=True)
 for j,(a,b) in enumerate([(286,334),(576,624),(866,914)]):f.edge('pipeline'+str(j),[(a,264),(b,264)])
 # Common probe and matched responses. Colored strips indicate signatures, not data.
 f.shape('probe_bg',45,386,240,151,'#FFFFFF')
 f.icon('probe_ic','database',61,410,55,BLUE)
 f.text('probe_name','共同探针',126,404,143,40,28,bold=True)
 f.text('probe_capacity','容量200\n每任务更新20',118,450,154,66,24,GRAY)
 f.shape('signature_bg',335,386,530,151,'#FFFFFF')
 f.text('signature_title','比较同一输入下的原子响应',351,396,498,40,28,bold=True)
 for row,y in enumerate([447,480]):
  f.text('response_label'+str(row),'原子'+(' A' if row==0 else ' B'),351,y-2,100,30,24,GRAY)
  for j in range(5):f.shape(f'vector{row}_{j}',468+j*44,y,34,22,(['#9BC4E5','#5F9AC7','#9BC4E5','#5F9AC7','#9BC4E5'] if row==0 else ['#B4A0D1','#D4C6E7','#B4A0D1','#D4C6E7','#B4A0D1'])[j])
 f.icon('compare_ic','search',744,450,48,TEAL)
 f.edge('probe_to_compare',[(286,460),(334,460)])
 f.edge('input_to_probe',[(165,345),(165,385)])
 f.edge('atoms_to_compare',[(1035,345),(1035,364),(600,364),(600,385)])
 f.text('probe_note','均值与标准差\n构成功能签名\n同一位置比较',906,397,244,126,24,GRAY)
 f.edge('compare_to_bus',[(600,538),(600,591)],NAVY,arrow=False)
 f.edge('pool_bus',[(215,592),(985,592)],NAVY,arrow=False)
 f.edge('shared_branch',[(215,592),(215,614)],TEAL)
 f.edge('private_branch',[(985,592),(985,614)],PURPLE)
 f.edge('candidate_branch',[(600,592),(600,614)],AMBER)
 pools=[(45,'shared','共享原子','多个任务共用',TEAL,PALE_TEAL,'git-merge'),(430,'candidate','候选原子','待后续任务确认',AMBER,PALE_AMBER,'hourglass'),(815,'private','私有原子','保留任务差异',PURPLE,PALE_PURPLE,'lock')]
 for x,id,title,sub,col,bg,ic in pools:
  f.shape(id+'_bg',x,615,340,155,bg)
  f.icon(id+'_ic',ic,x+25,632,34,col)
  f.text(id+'_title',title,x+72,630,240,38,28,col,True,'left')
  f.atoms(id+'_atom',x+65,684,[col]*5,24,18)
  f.text(id+'_sub',sub,x+15,723,310,34,24,col)
 # Deployment receives only shared/private weights, never the candidate cache.
 f.shape('deploy_bg',22,832,1156,155,PALE_TEAL)
 f.icon('deploy_ic','device-mobile',43,847,34,TEAL)
 f.text('deploy_title','部署调用',89,845,180,38,28,TEAL,True,'left')
 f.icon('route_ic','route',80,899,42,TEAL)
 f.text('task_label','已知任务编号',139,903,230,40,28,bold=True)
 f.atoms('routed_atoms',495,879,[TEAL,TEAL,TEAL,PURPLE,PURPLE],27,19)
 f.text('route_label','共享 + 本任务私有',438,923,360,36,28,TEAL,True)
 f.icon('device','device-desktop',947,876,60,TEAL)
 f.text('prediction','识别结果',1013,892,130,40,28,bold=True)
 f.edge('task_to_route',[(370,916),(437,916)],TEAL)
 f.edge('route_to_result',[(799,916),(946,916)],TEAL)
 f.edge('shared_to_route',[(215,771),(215,808),(525,808),(525,878)],TEAL,True)
 f.edge('private_to_route',[(985,771),(985,808),(663,808),(663,878)],PURPLE,True)
 f.text('footer','原子与响应条带为示意；虚线表示部署调用的权重，候选缓存仅用于训练后匹配。',35,1000,1130,30,24,GRAY)
 f.save()

def validation():
 f=Fig('图3_实验设计及研究证据链',1200,940)
 f.text('title','实验设计：用三类证据验证原子复用',30,15,1140,48,34,bold=True)
 f.text('subtitle','在统一条件下比较效果、检验机制并核算存储',35,69,1130,34,24,GRAY)
 f.shape('standard_bg',30,126,550,222,PALE_BLUE)
 f.shape('ego_bg',620,126,550,222,PALE_BLUE)
 f.icon('standard_ic','photo',54,147,58,BLUE)
 f.text('standard_title','标准视觉任务',134,145,420,42,28,BLUE,True,'left')
 f.text('standard_names','CIFAR-100 20T\nImageNet-R 20T / 40T',58,208,492,68,28,bold=True)
 for j,(x,label) in enumerate([(90,'T1'),(185,'T2'),(375,'T20/40')]):
  w=110 if j==2 else 65
  f.shape('standard_task'+str(j),x,294,w,36,'#FFFFFF')
  f.text('standard_t'+str(j),label,x,295,w,34,24,BLUE,True)
 f.edge('std_edge1',[(156,312),(184,312)])
 f.text('std_dots','···',272,293,70,36,28,BLUE)
 f.edge('std_edge2',[(343,312),(374,312)])
 f.icon('ego_ic','camera',645,147,58,BLUE)
 f.text('ego_title','第一视角动作帧',724,145,420,42,28,BLUE,True,'left')
 f.text('ego_names','IMPACT 自定义任务划分\nEmbodied-Ego / Ego-B',647,205,496,68,28,bold=True)
 f.text('ego_conditions','两组不重叠的10任务序列｜少样本分类',640,294,510,36,24,BLUE)
 f.edge('data_bus',[(305,349),(305,370),(895,370),(895,349)],BLUE,arrow=False)
 f.edge('data_to_protocol',[(600,370),(600,395)],BLUE)
 f.shape('protocol_bg',30,396,1140,78,'#F1F4F8')
 protocol=[(50,'cpu','冻结 ViT-B/16'),(440,'key','任务编号已知'),(830,'repeat','三个随机种子')]
 for j,(x,ic,label) in enumerate(protocol):
  f.icon('protocol_ic'+str(j),ic,x,416,38,NAVY)
  f.text('protocol_text'+str(j),label,x+51,417,270,36,28,bold=True)
 f.edge('protocol_stem',[(600,475),(600,499)],NAVY,arrow=False)
 f.edge('verification_bus',[(207,500),(993,500)],NAVY,arrow=False)
 f.edge('compare_branch',[(207,500),(207,519)],TEAL)
 f.edge('metrics_branch',[(993,500),(993,519)],AMBER)
 f.edge('middle_branch',[(600,500),(600,519)],PURPLE)
 cards=[(30,'comparison',TEAL,PALE_TEAL,'scale','方法对照','与哪些方法比较？','Linear Probe\nIndependent LoRA\nDualLoRA / InfLoRA\nFACADE'),(430,'ablation',PURPLE,PALE_PURPLE,'flask','机制消融','共享判断是否有效？','完整方法\n关闭候选确认\n参数匹配 / 随机匹配'),(830,'metrics',AMBER,PALE_AMBER,'chart-bar','部署评价','准确率与存储怎样变化？','最终平均准确率\n共享与私有分量\nFP16适配器权重')]
 for x,id,col,bg,ic,title,question,content in cards:
  f.shape(id+'_bg',x,520,340,290,bg)
  f.icon(id+'_ic',ic,x+22,540,48,col)
  f.text(id+'_title',title,x+82,543,230,44,28,col,True,'left')
  f.text(id+'_question',question,x+15,604,310,36,24,col,True)
  f.text(id+'_content',content,x+18,657,304,128,24,bold=False)
 f.edge('outcome_bus',[(207,811),(207,837),(993,837),(993,811)],NAVY,arrow=False)
 f.edge('outcome_down',[(600,811),(600,852)],NAVY)
 f.shape('goal_bg',70,853,1060,40,'#F1F4F8')
 f.text('goal','验证目标：确定精度与存储收益，检验功能匹配和候选确认的作用',80,857,1040,32,24,NAVY,True)
 f.text('footer','训练缓存单独核算；少样本动作帧实验按同一任务设置比较，设备时延另行验证。',35,905,1130,27,24,GRAY)
 f.save()

if __name__=='__main__':
 architecture();validation();print('Generated two editable diagrams with pictorial elements.')
