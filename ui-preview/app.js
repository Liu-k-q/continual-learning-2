'use strict';
function chart(){
  const t=current(), x=i=>42+i*157, y=v=>139-v/288*116;
  const values=DEMO.tasks.map((v,i)=>state.version==='current'?v.shared+v.private:(i+1)*96);
  const path=a=>a.slice(0,t.n).map((v,i)=>`${i?'L':'M'}${x(i)},${y(v)}`).join(' ');
  $('#chart').innerHTML=`<svg viewBox="0 0 550 174" role="img" aria-label="示例累积组件数：独立 LoRA ${t.baseline}，FACADE ${values[t.n-1]}">
    <g font-family="Segoe UI" font-size="11" fill="#727989">${[0,96,192,288].map(v=>`<line x1="42" x2="520" y1="${y(v)}" y2="${y(v)}" stroke="#eceef3"/><text x="6" y="${y(v)+4}">${v}</text>`).join('')}${[0,1,2].map(i=>`<text x="${x(i)-10}" y="165">T0${i+1}</text>`).join('')}</g>
    <line x1="${x(t.n-1)}" x2="${x(t.n-1)}" y1="15" y2="145" stroke="#dad4f6" stroke-dasharray="3 5"/>
    <path d="${path([96,192,288])}" fill="none" stroke="#9aa4b6" stroke-width="2" stroke-dasharray="5 4"/>
    <path d="${path(values)}" fill="none" stroke="#7965db" stroke-width="3"/>
    ${values.slice(0,t.n).map((v,i)=>`<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="#7965db" stroke="white" stroke-width="2"/>`).join('')}
    <circle cx="${x(t.n-1)}" cy="${y(t.baseline)}" r="3" fill="#9aa4b6"/>
    <text x="${x(t.n-1)+14}" y="${y(t.baseline)-8}" fill="#677286" font-size="12">独立 LoRA ${t.baseline}</text>
    <text x="${x(t.n-1)+14}" y="${y(values[t.n-1])+17}" fill="#715cc9" font-size="12">FACADE ${values[t.n-1]}</text></svg>`;
}

function relations(){
  const t=current(), reusable=state.method==='facade'&&state.version==='current';
  const routes=reusable?[
    {id:'S01',tasks:[0,1,2],name:'共享组件组',private:false},
    {id:'S02',tasks:[1,2],name:'共享组件组',private:false},
    {id:'P0'+t.n,tasks:[state.task],name:'当前任务私有组',private:true}
  ]:DEMO.tasks.map((_,i)=>({id:'P0'+(i+1),tasks:[i],name:'独立组件组',private:true}));
  const selected=routes.find(r=>r.id===state.route);
  const active=r=>selected?r.id===selected.id:r.tasks.includes(state.task);
  $('#relation-map').innerHTML=`<div class="relation-canvas"><svg class="relation-lines" viewBox="0 0 400 156" preserveAspectRatio="none" aria-hidden="true">${routes.map((r,j)=>r.tasks.filter(i=>i<t.n).map(i=>`<path d="M 110 ${26+i*52} C 180 ${26+i*52}, 220 ${26+j*52}, 290 ${26+j*52}" class="${active(r)&&(selected||i===state.task)?'linked':''} ${r.private?'private-link':''}"/>`).join('')).join('')}</svg><div class="relation-tasks">${DEMO.tasks.map((v,i)=>`<button data-relation-task="${i}" class="relation-task ${i===state.task?'current':''} ${selected?.tasks.includes(i)&&i<t.n?'connected':''}" aria-pressed="${i===state.task}"><b>T0${i+1}</b><span>${v.name}</span></button>`).join('')}</div><div class="relation-groups">${routes.map(r=>`<button data-route="${r.id}" aria-pressed="${state.route===r.id}" class="relation-group ${r.private?'private':''} ${active(r)?'connected':''}"><b>${r.id}</b><span>${r.private?'私有':'共享'}</span></button>`).join('')}</div></div>`;
  $('#relation-info').innerHTML=selected?`<b>${selected.id}</b> ${selected.name} · ${selected.tasks.filter(i=>i<t.n).map(i=>'T0'+(i+1)).join('、')||'尚未接入'} <button class="text-button" id="clear-route">返回任务视图</button>`:`<span><i class="blue"></i>共享</span><span><i class="orange"></i>私有</span><span class="relation-hint">代表性分组 · 点击查看关联</span>`;
  $$('[data-relation-task]').forEach(b=>b.onclick=()=>{state.task=Number(b.dataset.relationTask);state.route=null;render();});
  $$('[data-route]').forEach(b=>b.onclick=()=>{state.route=state.route===b.dataset.route?null:b.dataset.route;relations();});
  if($('#clear-route'))$('#clear-route').onclick=()=>{state.route=null;relations();};
}
// All numerical values and atom relations below are illustrative, not experiment results.
const DEMO = {
  tasks: [
    {name:'轴承板调整',label:'action_adjust_bearing_plate',newAccuracy:93.4,confidence:94.6,accuracy:91.2,shared:34,private:18,reuses:42},
    {name:'传动轴调整',label:'action_adjust_drive_shaft',newAccuracy:92.1,confidence:92.8,accuracy:90.8,shared:49,private:23,reuses:67},
    {name:'M6 螺母对齐',label:'action_align_M6_nut',newAccuracy:94.2,confidence:95.1,accuracy:91.5,shared:62,private:30,reuses:89}
  ],
  stages:[['提取新任务组件','将适配器拆分为可比较的功能原子。'],['比较功能响应','在统一探针上比较响应；颜色变化仅为机制示意。'],['复用与保留','示意匹配组件复用共享池，其余进入私有池。'],['示例整理完成','共享与私有组件共同构成当前任务的适配器。']]
};
const state={task:2,version:'current',method:'facade',page:'demo',route:null,stage:0,paused:false,timer:null};
const $=s=>document.querySelector(s);
const $$=s=>[...document.querySelectorAll(s)];
const names={demo:'应用演示',update:'任务更新',reuse:'复用分析',report:'评估导出'};
const headings={demo:'视觉适配',update:'任务更新',reuse:'复用分析',report:'评估导出'};
function current(){const t=DEMO.tasks[state.task],n=state.task+1,baseline=n*96;const shared=state.method==='facade'&&state.version==='current'?t.shared:0;const priv=shared?t.private:baseline;return {...t,n,baseline,shared,private:priv,total:shared+priv,saving:Math.round((1-(shared+priv)/baseline)*100)};}
function atoms(target,count){$(target).innerHTML=Array.from({length:count},(_,i)=>`<button class="atom ${i%4===3?'private':''}" data-atom="${i}" aria-label="查看组件 A${String(i+1).padStart(2,'0')} 详情">A${String(i+1).padStart(2,'0')}</button>`).join('');}
function render(){const t=current();$('#task').value=state.task;$('#version').value=state.version;$('#sample').src=`assets/sample-${state.task}.jpg`;$('#sample').alt=`第一视角样本：${t.name}`;$('#scene-title').textContent=t.name;$('#prediction').textContent=t.name;$('.image-counter').innerHTML=`0${t.n} <span>/ 03</span>`;$('#confidence').textContent=(t.confidence-(state.method==='independent'?.3:0)).toFixed(1)+'%';$('#confidence-bar').style.width=t.confidence+'%';$('#shared-count').textContent=t.shared;$('#private-count').textContent=t.private;$('#component-total').textContent=t.total+' 个';$('#shared-bar').style.width=t.shared/t.total*100+'%';$('#private-bar').style.width=t.private/t.total*100+'%';const comparisonTotal=state.version==='current'?DEMO.tasks[state.task].shared+DEMO.tasks[state.task].private:t.baseline;const reduction=Math.round((1-comparisonTotal/t.baseline)*100);$('#baseline-total').textContent=t.baseline;$('#facade-total').textContent=comparisonTotal;$('#saving').textContent=`−${reduction}%`;$('#saving-metric').innerHTML=reduction+'<small>%</small>';$('#new-accuracy').innerHTML=t.newAccuracy.toFixed(1)+'<small>%</small>';$('#accuracy').innerHTML=t.accuracy.toFixed(1)+'<small>%</small>';$('#task-count').textContent=t.n;$('#update-task').textContent=`T0${t.n} · ${t.name}`;$$('[data-method]').forEach(b=>{b.classList.toggle('selected',b.dataset.method===state.method);b.setAttribute('aria-pressed',String(b.dataset.method===state.method));});chart();relations();atoms('#all-atoms',24);$('#report-table').innerHTML=`<table><thead><tr><th>字段</th><th>当前状态</th></tr></thead><tbody>${[['来源','人工构造的界面演示数值'],['任务',t.name],['原始标签',t.label],['方法',state.method==='facade'?'FACADE':'独立 LoRA'],['版本',state.version==='current'?'复用后':'复用前'],['推理组件',t.total],['历史任务准确率（示例）',t.accuracy+'%']].map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join('')}</tbody></table>`;}
function navigate(page){if(!names[page])page='demo';state.page=page;$$('.page').forEach(p=>p.hidden=p.id!=='page-'+page);$$('nav button').forEach(b=>{b.classList.toggle('active',b.dataset.page===page);if(b.dataset.page===page)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});$('#page-name').textContent=names[page];$('#heading').textContent=headings[page];history.replaceState(null,'','#'+page);}
function stop(){clearTimeout(state.timer);state.timer=null;}
function reduced(){return matchMedia('(prefers-reduced-motion: reduce)').matches;}
function stageRender(){const [title,desc]=DEMO.stages[state.stage];$('#stage-number').textContent=`STEP 0${state.stage+1} / 04`;$('#stage-title').textContent=title;$('#stage-desc').textContent=desc;$('#flow-board').dataset.stage=state.stage;$('#stage-dots').innerHTML=DEMO.stages.map((_,i)=>`<i class="${i<=state.stage?'active':''}"></i>`).join('');$('#pause').textContent=state.stage===3?'已完成':state.paused?'继续':'暂停';$('#pause').disabled=state.stage===3;}
function schedule(){stop();if(!state.paused&&state.stage<3)state.timer=setTimeout(()=>{state.stage++;stageRender();schedule();},1800);}
function play(){stop();state.stage=0;state.paused=reduced();stageRender();if(!$('#process').open)$('#process').showModal();schedule();}
$('#task').addEventListener('change',e=>{state.task=Number(e.target.value);state.route=null;render();});$('#version').addEventListener('change',e=>{state.version=e.target.value;state.route=null;render();});$$('[data-method]').forEach(b=>b.onclick=()=>{state.method=b.dataset.method;state.route=null;render();});$('#prev').onclick=()=>{state.task=(state.task+2)%3;state.route=null;render();};$('#next').onclick=()=>{state.task=(state.task+1)%3;state.route=null;render();};$$('[data-page]').forEach(b=>b.onclick=()=>navigate(b.dataset.page));$$('[data-go]').forEach(b=>b.onclick=()=>navigate(b.dataset.go));$('.brand').onclick=e=>{e.preventDefault();navigate('demo');};['#open-process','#update-play','#reuse-play'].forEach(s=>$(s).onclick=play);$('.close-process').onclick=()=>$('#process').close();$('#process').addEventListener('close',stop);$('#pause').onclick=()=>{state.paused=!state.paused;stageRender();schedule();};$('#skip').onclick=()=>{stop();state.stage=3;stageRender();};$('#replay').onclick=play;
document.addEventListener('click',e=>{const a=e.target.closest('[data-atom]');if(!a)return;const i=Number(a.dataset.atom),priv=i%4===3,t=current();$('#detail-title').textContent=`A${String(i+1).padStart(2,'0')} · ${priv?'私有':'共享'}组件`;$('#detail-body').innerHTML=`<p class="fine-print">示例组件</p><div class="detail-row"><span>模型层</span><b>Block ${i%12+1} · Q</b></div><div class="detail-row"><span>首次出现</span><b>T01</b></div><div class="detail-row"><span>响应相似度（示例）</span><b>${(0.86+i*.003).toFixed(3)}</b></div><div class="detail-row"><span>当前任务</span><b>T0${t.n}</b></div><p class="fine-print">${priv?'任务专有路由':'共享使用关系'}</p>${(priv?[t.n]:Array.from({length:t.n},(_,j)=>j+1)).map(n=>`<span class="task-pill">T0${n}</span>`).join('')}`;$('#detail').showModal();});$('#close-detail').onclick=()=>$('#detail').close();
$('#export').onclick=()=>{const report={type:'FACADE UI DEMO — NOT EXPERIMENT RESULTS',exportedAt:new Date().toISOString(),task:current(),method:state.method,version:state.version};const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='facade-demo-report.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('#toast').textContent='已导出演示报告 · 非正式实验数据';$('#toast').classList.add('visible');setTimeout(()=>$('#toast').classList.remove('visible'),2500);};
$('#sample').onerror=()=>{$('#sample').onerror=null;$('#sample').src='assets/fallback.svg';};
DEMO.tasks.forEach((t,i)=>$('#task').options[i].textContent=`T0${i+1} · ${t.name}`);render();navigate(location.hash.slice(1));
