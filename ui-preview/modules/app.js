import {request,imageUrl,download} from './api.js';
import {state as s,save} from './state.js';
import {esc,icon,empty,finite,taskName} from './visuals.js';
import {context,workspace,recordsPage,componentsPage,selectedSamples,slide} from './pages.js';

const $=selector=>document.querySelector(selector);
const $$=selector=>[...document.querySelectorAll(selector)];
let records=[], record=null, baseline=null, comparison=null, revision=0, slideIndex=0, playTimer=null;
const titles={workspace:'任务工作台',records:'实验记录',components:'组件分析'};
for(const dialog of $$('dialog')){
  dialog.addEventListener('keydown',event=>{
    if(event.key!=='Tab')return;
    const controls=[...dialog.querySelectorAll('button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),[tabindex="0"]')].filter(el=>el.getClientRects().length);
    if(!controls.length){event.preventDefault();return;}
    const first=controls[0],last=controls[controls.length-1];
    if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}
    else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}
  });
}
function toast(message){$('#toast').textContent=message;$('#toast').classList.add('visible');setTimeout(()=>$('#toast').classList.remove('visible'),3500);}
function clamp(){
  s.task=Math.min(Math.max(0,s.task),record.numTasks-1);
  s.stage=s.stage===null?record.result.accuracy_matrix.length-1:Math.min(Math.max(0,s.stage),record.result.accuracy_matrix.length-1);
  if(!record.tasks[s.task].labels.includes(s.category))s.category='';
  s.sample=Math.min(s.sample,Math.max(0,selectedSamples(record,s).length-1));
}
function bindSelect(id, handler){const element=$(id);if(element)element.onchange=handler;}
function preserveInput(id, fn){const element=$(id);if(!element)return;element.oninput=()=>{const start=element.selectionStart,value=element.value;fn(value);render();const next=$(id);next.focus();next.setSelectionRange(start,start);};}
function render(){
  $('#nav').innerHTML=Object.entries(titles).map(([key,title])=>`<button data-page="${key}" aria-label="${title}" class="${s.page===key?'active':''}" ${s.page===key?'aria-current="page"':''}>${icon(key)}<span>${title}</span></button>`).join('');
  $('.mobile-tasks').hidden=s.page!=='workspace'||!record;
  $('.mobile-tasks').setAttribute('aria-expanded',String(s.drawer));
  $('#page-title').textContent=titles[s.page];$('#record-count').textContent=`${records.filter(x=>x.status==='available').length} 条可读记录`;
  $('#presentation-entry').disabled=!record;
  if(!record)return;
  clamp();save();$('#context').innerHTML=context(record,records,s);
  $('#body').innerHTML=s.page==='workspace'?workspace(record,baseline,comparison,s):s.page==='records'?recordsPage(records,record,baseline,comparison,s):componentsPage(record,s);
  bindSelect('#record-select',e=>selectRecord(e.target.value));
  bindSelect('#stage-select',e=>{s.stage=Number(e.target.value);render();});
  bindSelect('#sample-category',e=>{s.category=e.target.value;s.sample=0;render();});
  bindSelect('#compare-select',async e=>{s.comparison=e.target.value;await loadComparison();render();});
  bindSelect('#component-task',e=>{s.componentTask=e.target.value;render();});
  bindSelect('#component-layer',e=>{s.layer=e.target.value;render();});
  $$('[data-filter]').forEach(el=>el.onchange=()=>{s[el.dataset.filter]=el.value;render();});
  preserveInput('#task-search',v=>{s.search=v;});preserveInput('#component-search',v=>{s.component=v;});
  const image=$('#sample-image');if(image)image.onerror=()=>{image.closest('.sample-image-button').hidden=true;$('#image-error').hidden=false;};
  $$('.tabs [role=tab]').forEach((button,i,all)=>button.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();const j=(i+(e.key==='ArrowRight'?1:-1)+all.length)%all.length;s.tab=all[j].dataset.tab;render();$(`[data-tab="${s.tab}"]`).focus();}});
}
async function loadComparison(){
  baseline=null;comparison=null;
  const rid=record.id,bid=s.comparison;
  if(!bid)return;
  try{const [b,c]=await Promise.all([request('record',{id:bid}),request('compare',{left:rid,right:bid})]);if(record?.id===rid&&s.comparison===bid){baseline=b;comparison=c;}}
  catch(error){if(record?.id===rid&&s.comparison===bid){comparison={compatible:false,error:error.message,differences:[]};toast('对照读取失败，可刷新重试。');}}
}
async function selectRecord(id,initial=false){
  const token=++revision;$('#body').innerHTML='<div class="loading">正在读取实验与任务映射…</div>';
  try{
    const r=await request('record',{id});if(token!==revision)return;
    record=r;s.record=id;
    if(!initial){s.stage=null;s.sample=0;s.category='';s.component='';s.layer='';s.componentTask='';s.search='';}
    if(!initial||!records.some(x=>x.id===s.comparison))s.comparison=records.find(x=>x.status==='available'&&x.dataset===r.dataset&&x.seed===r.seed&&x.method==='baseline_a'&&x.id!==r.id)?.id||'';
    await loadComparison();if(token!==revision)return;render();
  }catch(error){if(token!==revision)return;record=null;$('#context').innerHTML='';render();$('#body').innerHTML=empty('无法读取记录',error.message,true);}
}
async function boot(){
  $('#body').innerHTML='<div class="loading">正在读取本地实验记录…</div>';
  try{
    const response=await request('records');records=response.records;
    const chosen=records.find(x=>x.status==='available'&&x.id===s.record)||records.find(x=>x.status==='available'&&x.dataset==='embodied_ego'&&x.seed===0&&x.method==='facade')||records.find(x=>x.status==='available');
    if(!chosen){record=null;$('#context').innerHTML='';render();$('#body').innerHTML=empty('没有可读取的实验记录','请检查项目 outputs 下已配置的结果目录。损坏记录不会转换为零值。',true);return;}
    await selectRecord(chosen.id,true);
  }catch(error){record=null;$('#context').innerHTML='';render();$('#body').innerHTML=empty('本地服务不可用',`${error.message} 请在 ui-preview 目录运行 start.ps1，再重新读取。`,true);}
}
function exportReport(format){
  if(!record||!baseline||!comparison)return toast('请选择有效的对照记录后导出。');
  const result={exportedAt:new Date().toISOString(),kind:'historical-experiment-comparison',current:{source:record.source,config:record.config,averageAccuracy:record.result.average_accuracy},baseline:{source:baseline.source,config:baseline.config,averageAccuracy:baseline.result.average_accuracy},comparison,selection:{task:s.task,stage:s.stage},mapping:record.mapping};
  if(format==='json')download('facade-comparison.json',JSON.stringify(result,null,2),'application/json');
  else {const rows=[['field','current','baseline'],['source',record.source,baseline.source],['compatible',comparison.compatible,''],['average_accuracy',record.result.average_accuracy,baseline.result.average_accuracy],['inference_components',record.totalComponents,baseline.totalComponents],['accuracy_difference_points',comparison.accuracyDifferencePoints,null],['component_reduction',comparison.componentReduction,null],...(comparison.differences||[]).map(d=>[d.field,typeof d.left==='object'?JSON.stringify(d.left):d.left,typeof d.right==='object'?JSON.stringify(d.right):d.right])];download('facade-comparison.csv',csv(rows),'text/csv;charset=utf-8');}
  toast('已导出历史记录与来源。');
}
function csv(rows){return '\uFEFF'+rows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n');}
function exportMatrix(){const rows=[['training_stage',...record.tasks.map(t=>taskName(t.id))],...record.result.accuracy_matrix.map((row,i)=>[taskName(i),...row.map(v=>finite(v)?v:'')])];download('facade-accuracy-matrix.csv',csv(rows),'text/csv;charset=utf-8');toast('已导出准确率矩阵，缺失值留空。');}
function showSlide(){
  $('#slide').innerHTML=slide(record,baseline,comparison,s,slideIndex);$('#slide-position').textContent=`${slideIndex+1} / 4`;
  $('[data-action="slide-prev"]').disabled=slideIndex===0;$('[data-action="slide-next"]').disabled=slideIndex===3;
  $('#slide-play').textContent=playTimer?'暂停':'自动播放';$('#presentation').classList.toggle('playing',!!playTimer);
}
function stopSlides(){clearInterval(playTimer);playTimer=null;$('#slide-play').textContent='自动播放';$('#presentation').classList.remove('playing');}
function exitSlides(){stopSlides();$('#presentation').close();if(document.fullscreenElement)document.exitFullscreen().catch(()=>{});}
$('#presentation-entry').onclick=()=>{if(!record)return;slideIndex=0;stopSlides();showSlide();$('#presentation').showModal();};
$('#presentation').addEventListener('close',()=>{stopSlides();if(document.fullscreenElement)document.exitFullscreen().catch(()=>{});});
$('#presentation').addEventListener('keydown',e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();slideIndex=Math.min(3,Math.max(0,slideIndex+(e.key==='ArrowRight'?1:-1)));stopSlides();showSlide();}});
document.addEventListener('click',async e=>{
  const button=e.target.closest('button,a');if(!button)return;
  if(button.dataset.page){s.page=button.dataset.page;s.drawer=false;render();return;}
  if(button.dataset.tab){s.tab=button.dataset.tab;render();return;}
  if(button.dataset.task!==undefined){s.task=Number(button.dataset.task);s.sample=0;s.category='';s.drawer=false;render();return;}
  if(button.dataset.cell){[s.stage,s.task]=button.dataset.cell.split(',').map(Number);s.category='';s.sample=0;render();return;}
  if(button.dataset.record){s.page='workspace';await selectRecord(button.dataset.record);return;}
  if(button.dataset.component){s.component=s.component===button.dataset.component?'':button.dataset.component;render();return;}
  const action=button.dataset.action;
  if(action==='refresh')return boot();
  if(action==='drawer'){s.drawer=!s.drawer;render();}
  if(action==='sample-prev'||action==='sample-next'){s.sample+=action==='sample-next'?1:-1;render();}
  if(action==='retry-image')render();
  if(action==='enlarge'){
    const sample=selectedSamples(record,s)[s.sample];$('#full-image').src=imageUrl(record.id,s.task,sample.index);$('#full-image-label').textContent=sample.label;$('#image-dialog').showModal();
  }
  if(action==='close-image')$('#image-dialog').close();
  if(action==='reset-components'){s.component='';s.componentTask='';s.layer='';render();}
  if(action==='export-json')exportReport('json');
  if(action==='export-csv')exportReport('csv');
  if(action==='export-matrix')exportMatrix();
  if(action==='exit-presentation')exitSlides();
  if(action==='fullscreen'){try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{toast('当前浏览器不支持全屏，可继续在窗口中演示。');}}
  if(action==='slide-prev'||action==='slide-next'){stopSlides();slideIndex=Math.max(0,Math.min(3,slideIndex+(action==='slide-next'?1:-1)));showSlide();}
  if(action==='slide-play'){
    if(playTimer)stopSlides();else{if(slideIndex===3)slideIndex=0;playTimer=setInterval(()=>{if(slideIndex<3)slideIndex++;else stopSlides();showSlide();},6500);}showSlide();
  }
});
window.addEventListener('hashchange',()=>{const q=new URLSearchParams(location.hash.slice(1));if(titles[q.get('page')]){s.page=q.get('page');render();}});
boot();
