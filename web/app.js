"use strict";
const $ = (id) => document.getElementById(id);
const app = {token:"", session:null, busy:false, job:null, vendors:[]};
let toastTimer;

async function api(path, options={}) {
  const headers = {"X-Agent-Token": app.token, ...(options.headers || {})};
  if (options.body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {...options, headers});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}
function toast(message) {
  $("toast").textContent = message; $("toast").hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").hidden = true, 5000);
}
function setBusy(value) {
  app.busy=value; $("thinking").hidden=!value;
  $("sendButton").disabled=value; $("messageInput").disabled=value;
  $("newChat").disabled=value; $("openDocument").disabled=value; $("changeDocument").disabled=value;
  document.querySelectorAll(".session-item,.suggestion").forEach((el)=>el.disabled=value);
}
function icon() {
  const span=document.createElement("span"); span.textContent="▤"; span.setAttribute("aria-hidden","true"); return span;
}
async function refreshSessions() {
  const data=await api("/api/sessions");
  $("sessionCount").textContent=data.sessions.length || "";
  const list=$("sessionList"); list.replaceChildren();
  if (!data.sessions.length) {
    const empty=document.createElement("div");empty.className="empty-sessions";empty.textContent="还没有会话，开始一次对话吧。";list.append(empty);return;
  }
  data.sessions.forEach((s)=>{
    const button=document.createElement("button");button.className="session-item"+(app.session===s.id?" active":"");
    button.disabled=app.busy; button.append(icon());
    const name=document.createElement("span");name.textContent=s.title;button.append(name);
    button.title=s.title;button.addEventListener("click",()=>loadSession(s.id));list.append(button);
  });
}
function setContext(ctx={}) {
  const path=ctx.current_pdf || "";
  $("documentName").textContent=path ? path.split("/").pop() : "尚未选择 PDF";
  $("documentName").title=path;
  $("vendorBadge").hidden=!ctx.vendor;$("vendorBadge").textContent=ctx.vendor || "";
  $("changeDocument").textContent=path ? "更换" : "选择文档";
}
function addMessage(role, text) {
  const row=document.createElement("div");row.className="message "+role;
  const avatar=document.createElement("div");avatar.className="avatar "+(role==="user"?"user-avatar":"agent-avatar");
  avatar.textContent=role==="user"?"我":"✦";
  const body=document.createElement("div");body.className="message-body";
  const label=document.createElement("div");label.className="message-label";label.textContent=role==="user"?"你":"芯片手册助手";
  const content=document.createElement("div");content.className="message-text";content.textContent=text;
  body.append(label,content);row.append(avatar,body);$("messages").append(row);
}
async function loadSession(id) {
  try {
    app.session=id;const data=await api("/api/sessions/"+encodeURIComponent(id));
    const target=$("messages");target.replaceChildren();
    data.messages.forEach((m)=>addMessage(m.role,m.content));
    $("welcome").hidden=data.messages.length>0;
    $("headerTitle").textContent=data.messages.find((m)=>m.role==="user")?.content.slice(0,28) || "新会话";
    setContext(data.context);$("sidebar").classList.remove("open");
    const active=await api("/api/jobs?session_id="+encodeURIComponent(id));
    if (active.job) {
      setBusy(true); app.job=active.job.id;
      pollJob(active.job.id,id);
    } else if (data.interrupted) {
      toast("上次执行中断，请检查日志并新建会话，系统不会自动重试。");
    }
    await refreshSessions();scrollBottom();
  } catch(e){toast(e.message);}
}
function scrollBottom() {$("conversation").scrollTop=$("conversation").scrollHeight;}
async function newSession() {
  const data=await api("/api/sessions",{method:"POST",body:"{}"});
  await loadSession(data.id);return data.id;
}
async function ensureSession() {return app.session || await newSession();}
async function pollJob(jobId, sessionId) {
  try {
    const job=await api("/api/jobs/"+encodeURIComponent(jobId));
    if(job.state==="running"){setTimeout(()=>pollJob(jobId,sessionId),1400);return;}
    app.job=null;setBusy(false);
    if(job.state==="error") {
      if(app.session===sessionId) {addMessage("assistant","本次任务未完成："+job.error);scrollBottom();}
      toast("任务未完成，请检查运行日志。");
    } else if(app.session===sessionId) {
      await loadSession(sessionId);
    }
    await refreshSessions();
  } catch(e){app.job=null;setBusy(false);toast("无法获取任务状态："+e.message);}
}
async function send(text) {
  if(app.busy || !text.trim())return;
  try {
    await ensureSession();
    const sid=app.session;
    $("welcome").hidden=true;addMessage("user",text);$("messageInput").value="";
    $("messageInput").style.height="auto";setBusy(true);scrollBottom();
    const result=await api("/api/sessions/"+encodeURIComponent(sid)+"/messages",{method:"POST",body:JSON.stringify({text})});
    app.job=result.job_id;pollJob(result.job_id,sid);
  } catch(e){setBusy(false);toast(e.message);}
}
async function openDocument() {
  try {
    await ensureSession();$("modalError").hidden=true;
    const data=await api("/api/documents");
    const select=$("documentSelect");select.replaceChildren(new Option("选择服务器上的文件",""));
    let group=null,last="";
    data.documents.forEach((doc)=>{
      if(doc.folder!==last){group=document.createElement("optgroup");group.label=doc.folder;select.append(group);last=doc.folder;}
      group.append(new Option(doc.name,doc.path));
    });
    $("documentPath").value="";$("vendorSelect").value="";
    $("documentDialog").showModal();
  }catch(e){toast(e.message);}
}
$("newChat").addEventListener("click",()=>newSession().catch((e)=>toast(e.message)));
$("toggleSidebar").addEventListener("click",()=>$("sidebar").classList.toggle("open"));
$("openDocument").addEventListener("click",openDocument);
$("changeDocument").addEventListener("click",openDocument);
$("documentSelect").addEventListener("change",(e)=>{
  $("documentPath").value=e.target.value;
  if(e.target.value.includes("/pdf_ST/"))$("vendorSelect").value="ST";
  else if(e.target.value.includes("/pdf_TI/"))$("vendorSelect").value="TI";
});
$("saveDocument").addEventListener("click",async()=>{
  const path=$("documentPath").value.trim(),vendor=$("vendorSelect").value;
  if(!path||!vendor){$("modalError").textContent="请选择 PDF 文件并指定厂商。";$("modalError").hidden=false;return;}
  $("saveDocument").disabled=true;
  try {
    const data=await api("/api/sessions/"+encodeURIComponent(app.session)+"/document",{method:"POST",body:JSON.stringify({path,vendor})});
    setContext(data.context);$("documentDialog").close();await refreshSessions();toast("已选择文档，现在可以开始对话。");
  } catch(e){$("modalError").textContent=e.message;$("modalError").hidden=false;}
  finally{$("saveDocument").disabled=false;}
});
$("chatForm").addEventListener("submit",(e)=>{e.preventDefault();send($("messageInput").value);});
$("messageInput").addEventListener("keydown",(e)=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();send(e.target.value);}});
$("messageInput").addEventListener("input",(e)=>{e.target.style.height="auto";e.target.style.height=Math.min(e.target.scrollHeight,140)+"px";});
document.querySelectorAll(".suggestion").forEach((button)=>button.addEventListener("click",()=>send(button.dataset.prompt)));
(async()=>{
  try{
    const res=await fetch("/api/bootstrap");if(!res.ok)throw new Error("服务未连接");
    const bootstrap=await res.json();app.token=bootstrap.token;app.vendors=bootstrap.vendors;
    bootstrap.vendors.forEach((v)=>$("vendorSelect").append(new Option(v,v)));
    await refreshSessions();
  }catch(e){document.querySelector(".connection").textContent="服务未连接";toast(e.message);}
})();
