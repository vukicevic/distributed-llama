#!/usr/bin/env python3
"""Minimal chat page for dllama-api: serves the page at / and passes /v1/* on to the API server (streaming)."""
import http.client, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API = ("127.0.0.1", int(sys.argv[2]) if len(sys.argv) > 2 else 9980)
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 on dllama</title><style>
body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#16181c;color:#e6e6e6;display:flex;flex-direction:column;height:100vh}
header{padding:8px 16px;border-bottom:1px solid #333;display:flex;gap:12px;align-items:center}
header b{flex:1} #stat{color:#9a9a9a;font-size:13px}
#log{flex:1;overflow:auto;padding:16px;max-width:900px;width:100%;margin:0 auto;box-sizing:border-box}
.m{white-space:pre-wrap;word-wrap:break-word;padding:10px 14px;border-radius:8px;margin:8px 0}
.user{background:#2b3a55;margin-left:15%} .assistant{background:#22252b;margin-right:5%}
form{display:flex;gap:8px;padding:12px 16px;max-width:900px;width:100%;margin:0 auto;box-sizing:border-box}
textarea{flex:1;min-height:60px;background:#22252b;color:inherit;border:1px solid #444;border-radius:8px;padding:8px;font:inherit}
button{background:#3b6fd4;color:#fff;border:0;border-radius:8px;padding:0 18px;font:inherit;cursor:pointer}
button.sec{background:#333}button:disabled{opacity:.5}
</style></head><body>
<header><b>Qwen4-35B-A3B &middot; distributed-llama, 4 nodes</b><span id="stat"></span><button class="sec" id="new" type="button">New chat</button></header>
<div id="log"></div>
<form id="f"><textarea id="t" placeholder="Message (Enter to send, Shift+Enter for a new line)" autofocus></textarea><button id="go">Send</button></form>
<script>
let msgs=[];const log=document.getElementById('log'),t=document.getElementById('t'),go=document.getElementById('go'),stat=document.getElementById('stat');
function add(role,text){const d=document.createElement('div');d.className='m '+role;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
document.getElementById('new').onclick=()=>{msgs=[];log.innerHTML='';stat.textContent=''};
t.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit()}});
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const q=t.value.trim();if(!q||go.disabled)return;t.value='';go.disabled=true;
 msgs.push({role:'user',content:q});add('user',q);const d=add('assistant','');let out='',n=0,t0=performance.now(),t1=0;
 try{const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:msgs,stream:true,max_tokens:2048})});
  if(!r.ok)throw new Error('HTTP '+r.status);
  const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
  for(;;){const {done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
   while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+1);if(!line.startsWith('data:'))continue;const p=line.slice(5).trim();if(p==='[DONE]')continue;
    try{const c=JSON.parse(p).choices[0].delta.content;if(c){if(!t1)t1=performance.now();out+=c;n++;d.textContent=out;log.scrollTop=log.scrollHeight;
     stat.textContent=n+' chunks, '+(n/((performance.now()-t1)/1000||1)).toFixed(1)+' chunks/s, first after '+((t1-t0)/1000).toFixed(1)+' s'}}catch(x){}}}
  msgs.push({role:'assistant',content:out})}
 catch(x){d.textContent=out+'\n[error: '+x.message+']';msgs.pop()}
 go.disabled=false;t.focus()};
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/v1/"): return self.proxy(None)
        body = PAGE.encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        self.proxy(self.rfile.read(int(self.headers.get("Content-Length", 0))))
    def proxy(self, body):
        try:
            c = http.client.HTTPConnection(*API, timeout=3600)
            c.request(self.command, self.path, body, {"Content-Type": "application/json"} if body is not None else {})
            r = c.getresponse()
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
            self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
            while True:
                chunk = r.read1(65536)
                if not chunk: break
                self.wfile.write(chunk); self.wfile.flush()
        except Exception as e:
            try: self.send_error(502, str(e))
            except Exception: pass
        self.close_connection = True

ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8081), H).serve_forever()
