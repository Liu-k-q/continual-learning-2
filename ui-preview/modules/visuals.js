export const esc = value => String(value ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const finite = v => typeof v === 'number' && Number.isFinite(v);
export const pct = v => finite(v) ? (v*100).toFixed(1)+'%' : '—';
export const number = v => finite(v) ? v.toLocaleString('zh-CN') : '—';
export const taskName = i => `T${String(i+1).padStart(2,'0')}`;
export const label = s => String(s||'').replace(/^action_/, '').replaceAll('_',' ');
export const mean = values => {const a=(values||[]).filter(finite);return a.length?a.reduce((x,y)=>x+y,0)/a.length:null;};
export function icon(type) {
  const paths = {workspace:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',records:'M5 3h14v18H5z M8 8h8 M8 12h8 M8 16h5',components:'M8 5h8 M6 8v8 M18 8v8 M8 19h8 M3 3h5v5H3z M16 3h5v5h-5z M3 16h5v5H3z M16 16h5v5h-5z'};
  return `<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[type]||paths.records}"/></svg>`;
}
export function empty(title, description, retry = false) {
  return `<div class="empty"><div class="empty-symbol">${icon('records')}</div><h2>${esc(title)}</h2><p>${esc(description)}</p>${retry?'<button class="primary" data-action="refresh">重新读取</button>':''}</div>`;
}
export function lineChart(matrix, stage, selectedTask) {
  const avgs = matrix.map(mean), w=650,h=190,left=40,right=610,top=20,bottom=150;
  const x=i=>left+i*(right-left)/Math.max(1,matrix.length-1), y=v=>bottom-v*(bottom-top);
  const points=avgs.map((v,i)=>finite(v)?`${i&&finite(avgs[i-1])?'L':'M'}${x(i)} ${y(v)}`:'').join(' ');
  return `<svg class="trend" viewBox="0 0 ${w} ${h}" role="img" aria-label="各评估阶段已学任务平均准确率"><g>${[0,.25,.5,.75,1].map(v=>`<line x1="${left}" x2="${right}" y1="${y(v)}" y2="${y(v)}" stroke="#edf0f4"/><text x="0" y="${y(v)+4}">${v*100}%</text>`).join('')}</g><line x1="${x(stage)}" x2="${x(stage)}" y1="${top}" y2="${bottom}" stroke="#c9bdf0" stroke-dasharray="3 4"/><path d="${points}" stroke="#7362c6" stroke-width="2.5" fill="none"/>${avgs.map((v,i)=>finite(v)?`<circle cx="${x(i)}" cy="${y(v)}" r="${i===stage?5:2.5}" fill="#7362c6"/>`:'').join('')}${matrix.map((_,i)=>`<text x="${x(i)}" y="176" text-anchor="middle">${taskName(i)}</text>`).join('')}</svg>`;
}
export function matrixTable(matrix, tasks, stage, selected) {
  return `<div class="table-scroll"><table class="matrix"><thead><tr><th>训练至 / 评估</th>${tasks.map(t=>`<th>${taskName(t.id)}</th>`).join('')}</tr></thead><tbody>${matrix.map((row,i)=>`<tr class="${i===stage?'current-stage':''}"><th>${taskName(i)}</th>${tasks.map(t=>{const v=row[t.id];return `<td><button data-cell="${i},${t.id}" ${!finite(v)?'disabled':''} class="${i===stage&&t.id===selected?'selected-cell':''}" style="background:${finite(v)?`rgba(116,96,195,${.06+v*.55})`:'#f7f8fa'}" aria-label="训练至 ${taskName(i)} 评估 ${taskName(t.id)}：${pct(v)}">${finite(v)?(v*100).toFixed(0):'—'}</button></td>`;}).join('')}</tr>`).join('')}</tbody></table></div>`;
}
