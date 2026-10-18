"""Reproducible editable diagrams. All shapes and labels are native draw.io cells."""
from pathlib import Path
import xml.etree.ElementTree as ET

OUT=Path(__file__).resolve().parent
NAVY='#243D5B'; BLUE='#457DB2'; TEAL='#258C83'; AMBER='#C98C32'; PURPLE='#8266A8'; GRAY='#7B8795'
PALE={'blue':'#EEF5FC','teal':'#EDF7F4','amber':'#FFF7E9','purple':'#F4F0FA','gray':'#F2F5F8'}
INK='#27384A';LINE='#8394A6'

class Figure:
 def __init__(self,name,w,h):
  self.name=name;self.w=w;self.h=h;self.i=0
  self.mx=ET.Element('mxfile',host='app.diagrams.net',version='24.7.17')
  dg=ET.SubElement(self.mx,'diagram',id=name,name=name)
  model=ET.SubElement(dg,'mxGraphModel',grid='0',page='1',pageScale='1',pageWidth=str(w),pageHeight=str(h),math='0',shadow='0')
  self.root=ET.SubElement(model,'root');ET.SubElement(self.root,'mxCell',id='0');ET.SubElement(self.root,'mxCell',id='1',parent='0')
 def box(self,id,text,x,y,w,h,color=BLUE,fill=None,shape='',fs=26,bold=True,stroke=True):
  st=f'rounded=1;arcSize=10;whiteSpace=wrap;html=1;fillColor={fill or PALE["blue"]};strokeColor={color if stroke else "none"};strokeWidth=1.7;fontSize={fs};fontStyle={1 if bold else 0};fontColor={INK};fontFamily=Microsoft YaHei;align=center;verticalAlign=middle;spacing=8;'
  if shape:st+=f'shape={shape};'
  if fill==color:st+='fontColor=#FFFFFF;'
  c=ET.SubElement(self.root,'mxCell',id=id,value=text.replace('\n','<br>'),style=st,vertex='1',parent='1')
  ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
  return c
 def text(self,id,text,x,y,w,h,fs=26,color=INK,bold=False,align='center'):
  c=self.box(id,text,x,y,w,h,fill='none',stroke=False,fs=fs,bold=bold)
  c.set('style',c.get('style')+f'fontColor={color};align={align};spacing=0;')
  return c
 def bg(self,id,x,y,w,h,fill):self.box(id,'',x,y,w,h,fill=fill,stroke=False)
 def edge(self,id,points,color=LINE,dashed=False,arrow=True):
  st=f'edgeStyle=none;html=1;strokeWidth=2;strokeColor={color};endArrow={"block" if arrow else "none"};endFill=1;endSize=8;'
  if dashed:st+='dashed=1;dashPattern=6 4;'
  c=ET.SubElement(self.root,'mxCell',id=id,value='',style=st,edge='1',parent='1')
  g=ET.SubElement(c,'mxGeometry',relative='1',**{'as':'geometry'})
  for key,p in [('sourcePoint',points[0]),('targetPoint',points[-1])]:ET.SubElement(g,'mxPoint',x=str(p[0]),y=str(p[1]),**{'as':key})
  if len(points)>2:
   arr=ET.SubElement(g,'Array',**{'as':'points'})
   for x,y in points[1:-1]:ET.SubElement(arr,'mxPoint',x=str(x),y=str(y))
 def heading(self,title,subtitle):
  self.text('title',title,30,20,self.w-60,48,32,NAVY,True)
  self.text('subtitle',subtitle,30,75,self.w-60,38,24,GRAY)
 def save(self):
  ET.indent(self.mx);ET.ElementTree(self.mx).write(OUT/(self.name+'.drawio'),encoding='utf-8',xml_declaration=True)

def roadmap():
 f=Figure('图1_研究思路与技术路线',1000,910)
 f.heading('研究思路与技术路线','围绕长期适应中的参数累积，建立可验证的精度与存储权衡')
 rows=[
  (145,'01','现实问题',BLUE,'blue','任务不断增加','独立LoRA\n逐任务累积','控制部署库存'),
  (295,'02','核心方法',TEAL,'teal','秩一功能原子','统一探针\n响应匹配','共享与私有\n分别保存'),
  (445,'03','机制检验',PURPLE,'purple','跨任务候选确认','对照与消融实验','检验复用条件'),
  (595,'04','部署评价',AMBER,'amber','精度与分量核算','两类配置比较','按预算选择配置')]
 for y,n,label,color,pale,a,b,c in rows:
  f.bg('band'+n,30,y,940,124,PALE[pale])
  f.box('num'+n,n,48,y+31,60,60,color,color,shape='ellipse',fs=24)
  f.text('lab'+n,label,120,y+37,145,48,26,color,True)
  for i,t in enumerate([a,b,c]):f.box('step'+n+str(i),t,290+i*220,y+27,200,70,color,'#FFFFFF',fs=24)
  for i in range(2):f.edge('within'+n+str(i),[(491+i*220,y+62),(509+i*220,y+62)],color)
  if n!='04':f.edge('next'+n,[(78,y+125),(78,y+149)],NAVY)
 f.box('output','研究产出：功能原子库 + 任务路由 + 部署存储评价',100,776,800,65,NAVY,PALE['gray'],fs=26)
 f.edge('last',[(78,720),(78,808),(99,808)],NAVY)
 f.text('boundary','验证范围：任务编号已知的视觉分类；尚未验证真实设备时延与闭环控制',50,855,900,35,22,GRAY)
 f.save()

def architecture():
 f=Figure('图2_FACADE总体框架',1200,1040)
 f.heading('FACADE 功能原子复用框架','训练阶段形成可复用原子库，部署阶段依据任务路由调用')
 f.bg('training_bg',28,130,1144,570,PALE['blue'])
 f.text('training_tag','训练阶段',50,143,150,40,26,BLUE,True)
 f.box('input','新任务\n训练输入',55,215,170,100,BLUE,'#FFFFFF',shape='parallelogram',fs=26)
 f.box('backbone','冻结视觉主干\nViT-B/16',285,215,220,100,BLUE,'#FFFFFF',fs=26)
 f.box('lora','临时LoRA\n与任务分类头',565,215,240,100,BLUE,'#FFFFFF',fs=26)
 f.box('atoms','分解秩一原子\n独立残差算子',865,215,275,100,BLUE,'#FFFFFF',fs=26)
 for i,(a,b) in enumerate([(225,284),(505,564),(805,864)]):f.edge('train'+str(i),[(a+1,265),(b,265)],BLUE)
 f.box('probe','FIFO探针缓冲区\n容量200',65,400,230,140,BLUE,'#FFFFFF',shape='cylinder3',fs=26)
 f.box('signature','统一探针激活 X\n响应均值 μ 与标准差 σ\n归一化功能签名',375,395,350,150,BLUE,'#FFFFFF',fs=26)
 f.box('match','同一注入位置\n余弦相似度匹配',825,420,315,100,BLUE,'#FFFFFF',shape='hexagon',fs=26)
 f.edge('probe_sig',[(296,470),(374,470)],BLUE)
 f.edge('input_probe',[(140,316),(140,365),(180,365),(180,399)],BLUE)
 f.edge('atom_sig',[(1002,316),(1002,355),(550,355),(550,394)],BLUE)
 f.edge('sig_match',[(726,470),(824,470)],BLUE)
 f.box('shared','共享池 S\n确认可复用原子',65,595,300,75,TEAL,PALE['teal'],fs=26)
 f.box('candidate','候选池 C\n等待后续任务确认',450,595,300,75,AMBER,PALE['amber'],fs=26)
 f.box('private','私有池 P\n保留任务差异',835,595,300,75,PURPLE,PALE['purple'],fs=26)
 # Matching fans out through one common bus, then writes pool records.
 f.edge('to_bus',[(982,521),(982,565),(215,565)],BLUE,arrow=False)
 f.edge('to_shared',[(215,565),(215,594)],TEAL)
 f.edge('to_candidate',[(600,565),(600,594)],AMBER)
 f.edge('to_private',[(985,565),(985,594)],PURPLE)
 f.text('note_probe','探针仅用于功能匹配，不参与梯度更新或最终推理',60,704,1080,35,24,GRAY)
 f.bg('deploy_bg',28,760,1144,220,PALE['teal'])
 f.text('deployment_tag','部署阶段',50,772,150,40,26,TEAL,True)
 f.box('task_id','已知任务编号',65,847,230,80,TEAL,'#FFFFFF',fs=26)
 f.box('route','任务原子路由\n共享 S + 必要私有 P',380,832,380,110,TEAL,'#FFFFFF',fs=26)
 f.box('predict','对应分类头\n输出识别结果',865,847,270,80,TEAL,'#FFFFFF',fs=26)
 f.edge('task_to_route',[(296,887),(379,887)],TEAL)
 f.edge('route_predict',[(761,887),(864,887)],TEAL)
 f.edge('shared_deploy',[(215,671),(215,742),(570,742),(570,831)],TEAL,dashed=True)
 f.edge('private_deploy',[(985,671),(985,742),(700,742),(700,831)],PURPLE,dashed=True)
 f.text('legend','实线：处理与数据流     虚线：部署所需权重     候选池不计入部署分量',45,993,1110,30,22,GRAY)
 f.save()

def decision():
 f=Figure('图3_共享候选与私有分配逻辑',1100,1120)
 f.heading('共享 候选与私有原子的分配逻辑','仅比较同一注入位置；以跨任务再次匹配确认共享')
 f.box('start','新任务原子及其功能签名',320,140,460,65,BLUE,PALE['blue'],fs=26)
 f.box('qshared','匹配共享池？',380,260,340,120,TEAL,PALE['teal'],shape='rhombus',fs=26)
 f.edge('s_q',[(550,206),(550,259)],BLUE)
 f.box('reuse','复用已有共享原子\n写入当前任务路由',35,285,280,90,TEAL,PALE['teal'],fs=24)
 f.edge('shared_yes',[(379,320),(316,320)],TEAL)
 f.text('yes1','是',322,280,45,32,24,TEAL,True)
 f.box('qcand','匹配候选池？',380,470,340,120,AMBER,PALE['amber'],shape='rhombus',fs=26)
 f.edge('shared_no',[(550,381),(550,469)],NAVY)
 f.text('no1','否',563,405,45,32,24,GRAY,True)
 f.box('promote','候选原子晋升共享\n更新来源与当前任务路由\n替换来源任务私有记录',35,680,455,130,TEAL,PALE['teal'],fs=26)
 f.box('newprivate','保留为当前任务私有原子\n同时登记候选记录\n等待后续任务再次确认',610,680,455,130,PURPLE,PALE['purple'],fs=26)
 f.edge('cand_yes',[(379,530),(262,530),(262,679)],TEAL)
 f.text('yes2','是',298,488,45,32,24,TEAL,True)
 f.edge('cand_no',[(721,530),(837,530),(837,679)],PURPLE)
 f.text('no2','否',755,488,45,32,24,PURPLE,True)
 # Three outcomes merge before accounting, never draw diagonal fan-in lines.
 f.edge('reuse_final',[(175,376),(175,640),(20,640),(20,865),(550,865)],TEAL,arrow=False)
 f.edge('promote_final',[(262,811),(262,865)],TEAL,arrow=False)
 f.edge('private_final',[(837,811),(837,865),(550,865)],PURPLE,arrow=False)
 f.box('count','部署分量 = 共享池原子数 + 全部任务私有原子数',150,925,800,80,NAVY,PALE['gray'],fs=26)
 f.edge('merge_count',[(550,865),(550,924)],NAVY)
 f.text('threshold','默认阈值：共享匹配 0.7；候选匹配 0.7',150,1040,800,35,24,GRAY)
 f.save()

def validation():
 f=Figure('图4_实验设计与证据链',1200,940)
 f.heading('实验设计与证据链','五组任务序列 × 方法对照 × 机制消融 × 部署评价')
 f.bg('datasets_bg',30,135,1140,180,PALE['blue'])
 f.text('datasets_tag','任务序列',50,146,170,40,26,BLUE,True)
 f.box('standard','标准视觉序列\nCIFAR-100 20T\nImageNet-R 20T / 40T',80,195,490,105,BLUE,'#FFFFFF',fs=24)
 f.box('ego','第一视角序列\nEmbodied-Ego / Ego-B 10T\nIMPACT帧自定义划分',630,195,490,105,BLUE,'#FFFFFF',fs=24)
 f.box('protocol','统一协议：冻结ViT-B/16｜任务编号已知｜随机种子0 / 1 / 2',95,365,1010,65,NAVY,PALE['gray'],fs=26)
 f.edge('data_bus',[(325,301),(325,335),(875,335),(875,301)],BLUE,arrow=False)
 f.edge('data_protocol',[(600,335),(600,364)],BLUE)
 f.bg('compare_bg',30,480,355,235,PALE['teal'])
 f.bg('ablate_bg',422,480,355,235,PALE['purple'])
 f.bg('evaluate_bg',815,480,355,235,PALE['amber'])
 f.text('compare_tag','方法对照',55,495,305,38,26,TEAL,True)
 f.text('ablate_tag','机制消融',447,495,305,38,26,PURPLE,True)
 f.text('evaluate_tag','部署评价',840,495,305,38,26,AMBER,True)
 f.box('baselines','Linear Probe\nIndependent LoRA\nDualLoRA / InfLoRA\nFACADE',60,550,295,140,TEAL,'#FFFFFF',fs=24,bold=False)
 f.box('ablations','完整方法\n关闭候选晋升\n参数匹配\n随机匹配',452,550,295,140,PURPLE,'#FFFFFF',fs=24,bold=False)
 f.box('metrics','最终平均准确率\n共享与私有分量\nFP16适配器权重\n训练缓存单独核算',845,550,295,140,AMBER,'#FFFFFF',fs=24,bold=False)
 f.edge('protocol_bus',[(600,431),(600,455)],NAVY,arrow=False)
 f.edge('methods_bus',[(207,479),(207,455),(992,455),(992,479)],NAVY,arrow=False)
 f.edge('middle_branch',[(600,455),(600,479)],NAVY)
 f.box('result','结论：评价精度与存储权衡，并检验功能匹配和候选确认的作用',80,785,1040,70,NAVY,PALE['gray'],fs=26)
 f.edge('lowerbus',[(207,716),(207,748),(992,748),(992,716)],NAVY,arrow=False)
 f.edge('center_down',[(600,716),(600,784)],NAVY)
 f.text('limits','适用边界：少样本动作帧分类；不等同于真实设备时延或机器人闭环验证',45,885,1110,35,24,GRAY)
 f.save()

if __name__=='__main__':
 roadmap();architecture();decision();validation()
 print('Generated 4 editable draw.io diagrams in',OUT)
