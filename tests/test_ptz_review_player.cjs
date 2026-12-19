// Run the generated page's state machine with an in-memory clock and a mock video.
// No browser data, user decisions, clipboard or downloaded sessions are accessed.
"use strict";
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const assert = require("node:assert/strict");
const base = path.resolve(process.argv[2]);
const body = fs.readFileSync(path.join(base,"desk.html"),"utf8").split("<script>")[1].split("</script>")[0];
let clock=0, callback, pending, filename;
const store=new Map(), elements={}, events={};
const g={clearRect(){},drawImage(){},moveTo(){},lineTo(){},stroke(){},beginPath(){}};
const element=()=>({style:{},disabled:false,textContent:"",classList:{add(){}},children:[],getAttribute(k){return this[k]},
  remove(){},insertBefore(){},getContext(){return g},click(){if(!this.disabled)this.onclick?.()}});
const get=id=>elements[id]??=element();
get("answers").children=Array.from({length:4},element);
const doc={getElementById:get,hidden:false,hasFocus:()=>!doc.hidden,
  body:{...element(),appendChild(script){
    assert.match(script.src,/^guides\/\d+\.js$/);
    clock+=20;vm.runInContext(fs.readFileSync(path.join(base,script.src),"ascii"),sandbox);script.onload();
  }},createElement(tag){return tag==="a"?{click(){filename=this.download}}:element()},
  querySelector:get};
const v=get("video");
Object.assign(v,{videoWidth:1920,videoHeight:1080,readyState:0,requestVideoFrameCallback(f){callback=f},
  load(){clock+=11;this.readyState=2;this.onloadedmetadata()},play(){this.paused=false;return Promise.resolve()},
  pause(){this.paused=true}});
Object.defineProperty(v,"currentTime",{get(){return this.at??0},set(t){
  this.at=t;this.seeking=true;pending=()=>{clock+=24;this.seeking=false;this.onseeked()}
}});
const sandbox=vm.createContext({document:doc,atob,Blob,URL,performance:{now:()=>clock},setInterval(){},setTimeout(){},
  window:{addEventListener:(k,v)=>events[k]=v,location:{hash:""}},
  localStorage:{getItem:k=>store.get(k),setItem:(k,v)=>store.set(k,v)}});
const run=code=>vm.runInContext(code,sandbox);
const seeked=()=>{while(pending){const f=pending;pending=null;f()}};
const press=key=>doc.onkeydown({key,preventDefault(){}});
const tick=()=>{assert(!v.paused);clock+=20;v.at+=.02;callback(clock,{mediaTime:v.at})};
function finish(){
  for(let i=0;!v.paused&&i<250;i++)tick();
  seeked();assert(run("seen&&!busy&&!watch&&!buttons[0].disabled"));
}
run(body);
assert(run("post&&cache.events.length===0"));
const count=run("current().length");
for(let i=0;i<count;i++){
  if(i%8===0){
    assert(run("!row&&begin===null"));clock+=240000;
    get("start").click()
  }
  seeked();
  assert(run("row.pair")==i+1);
  press("1");assert.equal(run("cache.events.length"),i);
  if(i===0){
    for(let j=0;j<8;j++)tick();
    const here=run("lastTick");
    press(" ");seeked();assert(v.paused);
    clock+=300;
    press("ArrowLeft");press("ArrowLeft");seeked();
    assert.equal(run("lastTick"),here-512);
    press("ArrowRight");seeked();assert.equal(run("lastTick"),here-256);
    doc.hidden=true;events.blur();clock+=20000;doc.hidden=false;events.focus();assert(v.paused);
    press(" ");seeked();assert(!v.paused)
  }
  finish();
  assert(run("lastTick===row.focus_pts&&show"));
  if(i===1){press("r");seeked();finish();assert(run("lastTick===row.end_pts"))}
  if(i===2){get("previous").click();seeked();assert(run("lastTick===row.end_pts||lastTick===row.focus_pts-row.step"))}
  if(i===3){
    for(let j=0;j<80;j++){press("ArrowLeft");seeked()}
    assert(run("lastTick===row.start_pts"));
    for(let j=0;j<80;j++){press("ArrowRight");seeked()}
    assert(run("lastTick===row.end_pts"));
    press("p");seeked();assert(run("lastTick===row.focus_pts"))
  }
  if(i===6){press("g");assert(!run("show"))}
  clock+=500;press("4");
}
assert.equal(run("cache.events.length"),count);
assert(run("!row&&begin===null&&cache.events.every(e=>e.elapsed_ms<10000)"));
get("save").click();assert.equal(filename,"rinkspace-review-B.json");
const mock=run("cache");
assert.equal(mock.events[0].pauseCount,1);assert.equal(mock.events[0].stepCount,3);
assert.equal(mock.events[0].autoReplays,0);assert.equal(mock.events[1].replays,1);
assert(mock.events.every(x=>x.segments.some(s=>s.phase==="auto_seek")));
if(process.argv[3]==="--mock-json")process.stdout.write(JSON.stringify({...mock,schema:"mock-only"}));
else console.log(count,"mock clips verified");
