"use strict";
const $ = (id) => document.getElementById(id);
const app = {token:"", session:null, busy:false, job:null, vendors:[], renameTarget:null, deleteTarget:null};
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
  $("newChat").disabled=value; $("openDocument").disabled=value; $("openTrace").disabled=value; $("changeDocument").disabled=value;
  document.querySelectorAll(".session-item,.session-action,.suggestion").forEach((el)=>el.disabled=value);
}
function icon() {
  const span=document.createElement("span"); span.textContent="▤"; span.setAttribute("aria-hidden","true"); return span;
}
function actionIcon(kind) {
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 24 24");svg.setAttribute("fill","none");svg.setAttribute("aria-hidden","true");
  const path=document.createElementNS("http://www.w3.org/2000/svg","path");
  path.setAttribute("d",kind==="rename" ? "M4 20l4-.8L19 8.2a2.1 2.1 0 0 0-3-3L5 16.2 4 20ZM14.5 6.7l2.8 2.8" : "M4 7h16M9 7V4h6v3m3 0-1 12H7L6 7m4 3v6m4-6v6");
  path.setAttribute("stroke","currentColor");path.setAttribute("stroke-width","1.7");
  path.setAttribute("stroke-linecap","round");path.setAttribute("stroke-linejoin","round");svg.append(path);return svg;
}
async function refreshSessions() {
  const data=await api("/api/sessions");
  $("sessionCount").textContent=data.sessions.length || "";
  const list=$("sessionList"); list.replaceChildren();
  if (!data.sessions.length) {
    const empty=document.createElement("div");empty.className="empty-sessions";empty.textContent="还没有会话，开始一次对话吧。";list.append(empty);return;
  }
  data.sessions.forEach((s)=>{
    const row=document.createElement("div");row.className="session-row";
    const button=document.createElement("button");button.className="session-item"+(app.session===s.id?" active":"");
    button.disabled=app.busy; button.append(icon());
    const name=document.createElement("span");name.textContent=s.title;button.append(name);
    button.title=s.title;button.addEventListener("click",()=>loadSession(s.id));row.append(button);
    const actions=document.createElement("div");actions.className="session-actions";
    const rename=document.createElement("button");rename.className="session-action";rename.type="button";
    rename.title="重命名";rename.setAttribute("aria-label","重命名会话 "+s.title);rename.append(actionIcon("rename"));rename.disabled=app.busy;
    rename.addEventListener("click",()=>openRename(s));
    const remove=document.createElement("button");remove.className="session-action session-delete";remove.type="button";
    remove.title="删除";remove.setAttribute("aria-label","删除会话 "+s.title);remove.append(actionIcon("delete"));remove.disabled=app.busy;
    remove.addEventListener("click",()=>openDelete(s));
    actions.append(rename,remove);row.append(actions);list.append(row);
  });
}
function setContext(ctx={}) {
  const path=ctx.current_pdf || "";
  $("documentName").textContent=path ? path.split("/").pop() : "尚未选择 PDF";
  $("documentName").title=path;
  $("vendorBadge").hidden=!ctx.vendor;$("vendorBadge").textContent=ctx.vendor || "";
  $("changeDocument").textContent=path ? "更换" : "选择文档";
}
// Build a small, safe Markdown subset with DOM nodes; never execute model-provided HTML.
function inlineMarkdown(parent, text) {
  const pattern=/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g;
  let last=0, match;
  while((match=pattern.exec(text))) {
    parent.append(document.createTextNode(text.slice(last,match.index)));
    const strong=match[0].startsWith("**");
    const node=document.createElement(strong?"strong":"code");
    node.textContent=match[0].slice(strong?2:1,strong?-2:-1);parent.append(node);
    last=pattern.lastIndex;
  }
  parent.append(document.createTextNode(text.slice(last)));
}
function renderMarkdown(container, text) {
  const lines=text.replace(/\r\n?/g,"\n").split("\n");
  const cells=(line)=>line.trim().replace(/^\||\|$/g,"").split("|").map((x)=>x.trim());
  const isSeparator=(line)=>/^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*\|?\s*$/.test(line);
  let i=0;
  while(i<lines.length) {
    const line=lines[i];
    if(!line.trim()){i++;continue;}
    if(line.includes("|") && i+1<lines.length && isSeparator(lines[i+1])) {
      const wrap=document.createElement("div");wrap.className="table-wrap";
      const table=document.createElement("table"),head=document.createElement("thead"),tr=document.createElement("tr");
      cells(line).forEach((value)=>{const th=document.createElement("th");inlineMarkdown(th,value);tr.append(th);});
      head.append(tr);table.append(head);i+=2;
      const body=document.createElement("tbody");
      while(i<lines.length && lines[i].trim() && lines[i].includes("|")) {
        const row=document.createElement("tr");cells(lines[i]).forEach((value)=>{const td=document.createElement("td");inlineMarkdown(td,value);row.append(td);});
        body.append(row);i++;
      }
      table.append(body);wrap.append(table);container.append(wrap);continue;
    }
    const heading=line.match(/^\s{0,3}(#{1,6})\s+(.+)$/);
    if(heading){const h=document.createElement("h"+Math.min(heading[1].length+2,6));inlineMarkdown(h,heading[2]);container.append(h);i++;continue;}
    if(/^\s*[-*]\s+/.test(line)) {
      const list=document.createElement("ul");
      while(i<lines.length && /^\s*[-*]\s+/.test(lines[i])) {const li=document.createElement("li");inlineMarkdown(li,lines[i].replace(/^\s*[-*]\s+/,""));list.append(li);i++;}
      container.append(list);continue;
    }
    const p=document.createElement("p");inlineMarkdown(p,line);container.append(p);i++;
  }
}
function addMessage(role, text, kind) {
  const row=document.createElement("div");row.className="message "+role+(kind?" message-"+kind:"");
  const avatar=document.createElement("div");avatar.className="avatar "+(role==="user"?"user-avatar":"agent-avatar");
  avatar.textContent=role==="user"?"我":kind==="warning"?"!":"✦";
  const body=document.createElement("div");body.className="message-body";
  const label=document.createElement("div");label.className="message-label";label.textContent=role==="user"?"你":kind==="progress"?"处理过程":kind==="warning"?"运行警告":"芯片手册助手";
  const content=document.createElement("div");content.className="message-text";
  if(role==="assistant" && kind!=="warning")renderMarkdown(content,text);else content.textContent=text;
  body.append(label,content);row.append(avatar,body);$("messages").append(row);
}
async function loadSession(id) {
  try {
    app.session=id;const data=await api("/api/sessions/"+encodeURIComponent(id));
    const target=$("messages");target.replaceChildren();
    data.messages.forEach((m)=>addMessage(m.role,m.content,m.kind));
    $("welcome").hidden=data.messages.length>0;
    $("headerTitle").textContent=data.title;
    $("headerTitle").title=data.title;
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
function openRename(session) {
  app.renameTarget=session; $("renameError").hidden=true; $("sessionName").value=session.title;
  $("renameDialog").showModal(); $("sessionName").focus(); $("sessionName").select();
}
function openDelete(session) {
  app.deleteTarget=session; $("deleteError").hidden=true;
  $("deleteDescription").textContent="确定删除“"+session.title+"”吗？";
  $("deleteDialog").showModal();
}
document.querySelectorAll("[data-close]").forEach((button)=>button.addEventListener("click",()=>$(button.dataset.close).close()));
$("renameForm").addEventListener("submit",async(e)=>{
  e.preventDefault();
  const title=$("sessionName").value.trim(); if(!title){$("renameError").textContent="请输入会话名称。";$("renameError").hidden=false;return;}
  const target=app.renameTarget; $("renameSave").disabled=true;
  try{
    const data=await api("/api/sessions/"+encodeURIComponent(target.id)+"/rename",{method:"POST",body:JSON.stringify({title})});
    if(app.session===target.id){$("headerTitle").textContent=data.title;$("headerTitle").title=data.title;}
    $("renameDialog").close();await refreshSessions();toast("会话名称已更新。");
  }catch(err){$("renameError").textContent=err.message;$("renameError").hidden=false;}
  finally{$("renameSave").disabled=false;}
});
$("deleteConfirm").addEventListener("click",async()=>{
  const target=app.deleteTarget; $("deleteConfirm").disabled=true;
  try{
    await api("/api/sessions/"+encodeURIComponent(target.id)+"/delete",{method:"POST",body:"{}"});
    $("deleteDialog").close();
    if(app.session===target.id){
      app.session=null; $("messages").replaceChildren(); $("welcome").hidden=false;
      $("headerTitle").textContent="新会话";$("headerTitle").title="";setContext({});
    }
    await refreshSessions();toast("会话已删除，抽取结果和日志仍然保留。");
  }catch(err){$("deleteError").textContent=err.message;$("deleteError").hidden=false;}
  finally{$("deleteConfirm").disabled=false;}
});
$("newChat").addEventListener("click",()=>newSession().catch((e)=>toast(e.message)));
$("toggleSidebar").addEventListener("click",()=>$("sidebar").classList.toggle("open"));
$("openTrace").addEventListener("click",async()=>{
  if(!app.session){toast("请先选择一个有对话记录的会话。");return;}
  const viewer=window.open("about:blank","_blank");
  $("openTrace").disabled=true;
  try {
    const data=await api("/api/sessions/"+encodeURIComponent(app.session)+"/trace",{method:"POST",body:"{}"});
    const url="http://127.0.0.1:19090/reports/"+encodeURIComponent(data.report_id)+"/dummy?dataset=datasheet_trace_replay&subset=default&tab=predictions&root_path="+encodeURIComponent(data.root_path);
    if(viewer){viewer.opener=null;viewer.location.href=url;}
    else {toast("Trace 已导出，请允许弹窗后重试。");}
  } catch(e){if(viewer)viewer.close();toast(e.message);}
  finally{$("openTrace").disabled=app.busy;}
});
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
    setContext(data.context);$("documentDialog").close();await loadSession(app.session);toast("已选择文档，现在可以开始对话。");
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
