// Requires an existing Playwright install; never downloads a browser.
const {chromium}=require(process.env.FACADE_PLAYWRIGHT || 'playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const base=process.env.FACADE_URL||'http://127.0.0.1:8765';
const out=path.resolve(__dirname,'../screenshots/v3');fs.mkdirSync(out,{recursive:true});
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.FACADE_BROWSER||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
 const context=await browser.newContext({viewport:{width:1366,height:768},acceptDownloads:true});
 const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
 const records=(await (await fetch(base+'/api/records')).json()).records;
 const facade=records.find(r=>r.dataset==='embodied_ego'&&r.method==='facade'&&r.seed===0);
 const other=records.find(r=>r.dataset==='embodied_ego'&&r.method==='baseline_a'&&r.seed===1);
 const seed1=records.find(r=>r.dataset==='embodied_ego'&&r.method==='facade'&&r.seed===1);
 const baseline=records.find(r=>r.dataset==='embodied_ego'&&r.method==='baseline_a'&&r.seed===0);
 const bdata=records.find(r=>r.dataset==='embodied_ego_b'&&r.method==='facade'&&r.seed===0);
 async function ready(){await page.waitForSelector('.metric strong');}
 async function shot(name){await page.screenshot({path:path.join(out,name+'.png'),fullPage:true,animations:'disabled',style:'#toast{visibility:hidden}'});}
 async function noOverflow(){assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'horizontal page overflow');}
 async function nav(pageName){await page.locator(`#nav [data-page="${pageName}"]`).click();}
 await page.goto(base);await ready();
 assert.deepEqual(await page.locator('.metric strong').allTextContents(),['35.0%','36.7%','890']);
 assert.match(await page.locator('.contrast').innerText(),/7.3%/);
 for(const [w,h] of [[1366,768],[1920,1080],[820,1180],[390,844]]){
  await page.setViewportSize({width:w,height:h});await noOverflow();await shot('workspace-'+w);
  if(w<=950){await page.locator('[data-action="drawer"]').first().click();assert(await page.locator('.task-list').isVisible());await page.locator('[data-task="3"]').click();assert.match(await page.locator('.detail-title h1').innerText(),/T04\s+视觉适配任务/);}
 }
 await page.setViewportSize({width:1366,height:768});
 await page.locator('[data-task="9"]').click();await page.selectOption('#stage-select','0');
 assert.equal(await page.locator('.metric strong').first().innerText(),'—');
 await page.locator('[data-task="0"]').click();assert.equal(await page.locator('#stage-select').inputValue(),'0');
 await page.selectOption('#stage-select','9');await page.reload();await ready();assert.equal(await page.locator('#stage-select').inputValue(),'9');
 await page.locator('[data-tab="samples"]').first().click();await page.locator('#sample-image').evaluate(i=>i.decode());assert.match(await page.locator('.sample-info').innerText(),/未记录预测/);
 await shot('samples');await page.locator('[data-action="sample-next"]').click();assert.match(await page.locator('.sample-controls').innerText(),/2 \/ 100/);
 await page.locator('[data-action="enlarge"]').click();assert(await page.locator('#image-dialog').isVisible());await page.keyboard.press('Tab');assert(await page.evaluate(()=>document.querySelector('#image-dialog').contains(document.activeElement)));await page.keyboard.press('Escape');assert(!(await page.locator('#image-dialog').isVisible()));
 const category=await page.locator('#sample-category option').nth(1).getAttribute('value');await page.selectOption('#sample-category',category);assert.match(await page.locator('.sample-controls').innerText(),/1 \/ 20/);
 await page.route('**/api/sample?**',route=>route.fulfill({status:404,body:'missing'}));await page.locator('[data-action="sample-next"]').click();await page.waitForSelector('#image-error:not([hidden])');await shot('missing-image');await page.unroute('**/api/sample?**');await page.locator('[data-action="retry-image"]').click();await page.locator('#sample-image').evaluate(i=>i.decode());
 await page.locator('.tabs [data-tab="samples"]').focus();await page.keyboard.press('ArrowRight');assert.equal(await page.locator('.tabs [aria-selected="true"]').innerText(),'评估');await shot('evaluation');await noOverflow();await page.locator('[data-cell="1,1"]').click();assert.equal(await page.locator('#stage-select').inputValue(),'1');assert.match(await page.locator('.detail-title h1').innerText(),/T02/);
 let download=page.waitForEvent('download');await page.locator('[data-action="export-matrix"]').click();await (await download).saveAs(path.join(out,'matrix.csv'));assert(fs.readFileSync(path.join(out,'matrix.csv'),'utf8').includes('0.35'));
 await nav('records');await shot('records');await page.selectOption('[data-filter="method"]','facade');assert.equal(await page.locator('.records-table tbody tr').count(),6);
 await page.selectOption('#compare-select',other.id);await page.waitForSelector('.notice');assert.match(await page.locator('.notice').innerText(),/不可直接比较/);assert.equal(await page.locator('.comparison-metrics').count(),0);await shot('incompatible');
 await page.selectOption('#compare-select',baseline.id);await page.waitForSelector('.comparison-metrics');assert.match(await page.locator('.comparison-metrics').innerText(),/-0.20/);
 download=page.waitForEvent('download');await page.locator('[data-action="export-json"]').click();await(await download).saveAs(path.join(out,'comparison.json'));assert.equal(JSON.parse(fs.readFileSync(path.join(out,'comparison.json'))).comparison.leftComponents,890);
 download=page.waitForEvent('download');await page.locator('[data-action="export-csv"]').click();await(await download).saveAs(path.join(out,'comparison.csv'));
 await page.selectOption('#record-select',seed1.id);await page.waitForFunction(id=>document.querySelector('#record-select')?.value===id&&document.querySelector('.comparison-metrics'),seed1.id);assert.match(await page.locator('.page-heading').innerText(),/实验记录/);
 await page.selectOption('#record-select',bdata.id);await page.waitForFunction(id=>document.querySelector('#record-select')?.value===id&&document.querySelector('.comparison-metrics'),bdata.id);
 await page.selectOption('#record-select',facade.id);await page.waitForFunction(id=>document.querySelector('#record-select')?.value===id&&document.querySelector('.comparison-metrics'),facade.id);
 await nav('components');await shot('components');const total=await page.locator('.event').count();assert(total>0);await page.locator('[data-component]').first().click();assert(await page.locator('.event').count()<total);await page.locator('[data-action="reset-components"]').first().click();await page.selectOption('#component-task','0');assert.equal(await page.locator('.event').count(),0);await shot('components-empty');await page.locator('[data-action="reset-components"]').first().click();
 await nav('workspace');await page.locator('[data-tab="overview"]').click();const before=page.url();await page.locator('#presentation-entry').click();assert(await page.locator('#presentation').isVisible());await page.locator('[data-action="fullscreen"]').click();await page.waitForFunction(()=>!!document.fullscreenElement);await page.locator('[data-action="fullscreen"]').click();
 for(let i=0;i<4;i++){await shot('presentation-'+i);if(i<3)await page.locator('[data-action="slide-next"]').click();}
 await page.locator('[data-action="slide-play"]').click();assert.equal(await page.locator('#slide-play').innerText(),'暂停');await page.locator('[data-action="slide-play"]').click();assert.equal(await page.locator('#slide-play').innerText(),'自动播放');await page.keyboard.press('Escape');assert.equal(page.url(),before);
 await page.emulateMedia({reducedMotion:'reduce'});assert.equal(await page.locator('.tab-content').evaluate(el=>getComputedStyle(el).animationName),'none');
 for(const p of ['workspace','records','components']){await nav(p);await page.setViewportSize({width:390,height:844});await noOverflow();await shot(p+'-mobile');await page.setViewportSize({width:1366,height:768});}
 // Failure and recovery states without altering project data.
 await page.route('**/api/record?*',route=>route.fulfill({status:422,json:{error:'记录结构损坏'}}));await page.reload();await page.waitForSelector('.empty h2');assert.equal(await page.locator('.empty h2').innerText(),'无法读取记录');await shot('corrupt-record');await page.unroute('**/api/record?*');
 await page.route('**/api/records?*',route=>route.fulfill({json:{records:records.map((r,i)=>i===0?{id:r.id,source:r.source,status:'invalid',error:'损坏记录'}:r)}}));await page.reload();await page.waitForSelector('#record-select');await nav('records');assert.equal(await page.locator('.tag.red').count(),1);await shot('invalid-index-entry');await page.unroute('**/api/records?*');

 await page.route('**/api/records?*',route=>route.fulfill({json:{records:[]}}));await page.reload();await page.waitForSelector('.empty h2');assert.equal(await page.locator('.empty h2').innerText(),'没有可读取的实验记录');await shot('empty-records');await page.unroute('**/api/records?*');
 await page.route('**/api/records?*',route=>route.abort());await page.reload();await page.waitForSelector('.empty h2');assert.equal(await page.locator('.empty h2').innerText(),'本地服务不可用');await shot('service-error');await page.unroute('**/api/records?*');await page.locator('.empty [data-action="refresh"]').click();await page.waitForSelector('#record-select');
 for(const url of ['/server.py','/../experiment.py','/%2e%2e/experiment.py','/api/sample?record='+facade.id+'&task=-1&sample=0','/api/record?id=unknown']){const res=await fetch(base+url);assert(res.status>=400,url);}
 for(const version of ['v1','v2']){await page.goto(base+'/versions/'+version+'/');await page.waitForSelector('#prediction');assert.equal(await page.locator('#prediction').innerText(),'M6 螺母对齐');}
 assert.deepEqual(errors,[]);console.log('PASS: real data, source exports, independent task/stage, both datasets/seeds, sample filtering/missing recovery, comparison guard, component events, presentation, four widths, reduced motion, empty/service failure, read restrictions, V1/V2.');
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
