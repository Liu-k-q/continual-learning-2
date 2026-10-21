from pathlib import Path
import xml.etree.ElementTree as E

OUT=Path('挑战杯申报/申报书配图_结构优化');OUT.mkdir(exist_ok=True)
navy='#243D5B';teal='#258C83';gray='#718096';amber='#B57824'
mx=E.Element('mxfile',host='app.diagrams.net',version='24.7.17')
dg=E.SubElement(mx,'diagram',id='results',name='核心成果对比')
model=E.SubElement(dg,'mxGraphModel',grid='0',page='1',pageScale='1',pageWidth='1100',pageHeight='980',math='0',shadow='0')
root=E.SubElement(model,'root');E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0')
def box(id,text,x,y,w,h,fill='none',fs=25,color=navy,bold=False,align='center'):
 fs=22 if fs<=24 else 26 if fs<=30 else 34
 st=f'rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=none;fontSize={fs};fontStyle={int(bold)};fontColor={color};fontFamily=Microsoft YaHei;align={align};verticalAlign=middle;spacing=0;'
 c=E.SubElement(root,'mxCell',id=id,value=text.replace('\n','<br>'),style=st,vertex='1',parent='1')
 E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
box('title','核心成果：减少重复权重，保留识别能力',30,18,1040,50,fs=32,bold=True)
box('subtitle','箭头左：独立 LoRA  ｜  箭头右：FACADE（默认配置）',40,76,1020,36,fs=25,color=gray)
box('header_bg','',30,132,1040,58,fill='#EEF5FC')
box('dataset_header','任务序列',48,143,260,36,fs=26,bold=True)
box('component_header','适配器分量数',332,143,330,36,fs=26,bold=True)
box('accuracy_header','最终平均准确率',696,143,348,36,fs=26,bold=True)
rows=[
 ('imagenet','ImageNet-R\n40个任务','3840 → 3085','减少约19.7%','81.44% → 81.02%','下降0.42个百分点','#EDF7F4'),
 ('ego','Embodied-Ego\n10个任务','960 → 885','约少存75个分量','35.90% → 35.63%','下降0.27个百分点','#F2F6FB'),
 ('egob','Embodied-Ego-B\n10个任务','960 → 877','约少存83个分量','44.56% → 44.07%','下降0.49个百分点','#F2F6FB')]
for j,(id,name,comp,delta,acc,accdelta,fill) in enumerate(rows):
 y=206+j*156
 box(id+'_bg','',30,y,1040,138,fill=fill)
 box(id+'_name',name,45,y+24,265,90,fs=25,bold=True)
 box(id+'_components',comp,330,y+23,335,48,fs=35,color=teal,bold=True)
 box(id+'_saving',delta,330,y+82,335,36,fs=25,color=teal,bold=True)
 box(id+'_accuracy',acc,690,y+26,360,44,fs=29,bold=True)
 box(id+'_accuracy_delta',accdelta,690,y+82,360,36,fs=24,color=gray)
box('five_sequences','五组任务序列中，默认配置均减少分量，幅度约7.8%–19.7%。',35,680,1030,40,fs=25,color=teal,bold=True)
box('memory_bg','',30,744,1040,128,fill='#FFF6E8')
box('memory_label','存储优先配置  FACADE-Mem',55,756,990,36,fs=26,color=amber,bold=True)
box('memory_value','仅保留约28%–31%的分量',55,802,600,40,fs=30,color=amber,bold=True)
box('memory_cost','需接受更大的精度损失',675,805,365,36,fs=24,color=amber)
box('source_note','数值为三个随机种子的均值（分量数取整）；完整均值及标准差见所附论文表I。',35,896,1030,30,fs=22,color=gray)
box('scope_note','分量统计覆盖全部已学任务的共享与私有权重，不包含基础模型、分类头及训练缓存。',35,936,1030,30,fs=21,color=gray)
E.indent(mx)
E.ElementTree(mx).write(OUT/'图4_核心成果对比.drawio',encoding='utf-8',xml_declaration=True)

# Reuse the existing experiment design drawing, clarifying that it shows questions to test.
source=Path('挑战杯申报/申报书配图/图4_实验设计与证据链.drawio')
tree=E.parse(source)
for c in tree.findall('.//mxCell'):
 if c.get('value','').startswith('结论：'):
  c.set('value','验证目标：比较精度与存储，检验功能匹配和候选确认的作用')
tree.write(OUT/'图3_实验设计与证据链.drawio',encoding='utf-8',xml_declaration=True)
print('Created editable results comparison and revised validation diagram.')
