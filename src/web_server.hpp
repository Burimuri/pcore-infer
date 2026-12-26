#pragma once
#include "engine_core.hpp"
#include <httplib.h>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace pcore {

struct ModelPreset {
    std::string id;
    std::string label;
    std::string main_file;
    std::string main_url;
    std::string draft_file;
    std::string draft_url;
};

inline const std::vector<ModelPreset>& get_presets() {
    static const std::vector<ModelPreset> presets = {
        {
            "small", "8 GB RAM — Qwen2.5 3B + 0.5B Draft (Schnell)",
            "models/qwen2.5-3b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
            "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        },
        {
            "medium", "16 GB RAM — Qwen2.5 7B + 0.5B Draft (Ausgewogen)",
            "models/qwen2.5-7b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
            "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        },
        {
            "large", "32+ GB RAM — Qwen2.5 14B + 0.5B Draft (Stark)",
            "models/qwen2.5-14b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/resolve/main/qwen2.5-14b-instruct-q4_k_m.gguf",
            "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
        }
    };
    return presets;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: if (c >= 0x20) out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

inline std::string parse_json_str(const std::string& body, size_t& pos) {
    pos = body.find('\"', pos);
    if (pos == std::string::npos) return "";
    ++pos;
    std::string res;
    while (pos < body.size()) {
        char c = body[pos++];
        if (c == '\\' && pos < body.size()) {
            char next = body[pos++];
            if (next == 'n') res.push_back('\n');
            else if (next == 't') res.push_back('\t');
            else res.push_back(next);
        } else if (c == '\"') {
            break;
        } else {
            res.push_back(c);
        }
    }
    return res;
}

inline std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t pos = 0;
    while (true) {
        size_t rpos = body.find("\"role\"", pos);
        if (rpos == std::string::npos) break;
        rpos = body.find(':', rpos);
        if (rpos == std::string::npos) break;
        std::string role = parse_json_str(body, rpos);

        size_t cpos = body.find("\"content\"", rpos);
        if (cpos == std::string::npos) break;
        cpos = body.find(':', cpos);
        if (cpos == std::string::npos) break;
        std::string content = parse_json_str(body, cpos);

        if (!role.empty()) msgs.push_back({role, content});
        pos = cpos;
    }
    return msgs;
}

static const char* kChatHtml = R"HTML(<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>pcore-infer v3.0 — Local AI</title>
<style>
  body{margin:0;background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif;display:flex;flex-direction:column;height:100vh}
  header{padding:12px 20px;background:#161b22;border-bottom:1px solid #30363d;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
  .badge{font-size:12px;background:#238636;padding:4px 10px;border-radius:12px}
  .btn-sec{background:#21262d;color:#e6edf3;border:1px solid #30363d;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:13px}
  #setup{padding:24px;max-width:700px;margin:30px auto;background:#161b22;border:1px solid #30363d;border-radius:12px;display:none}
  .preset{display:flex;justify-content:space-between;align-items:center;padding:12px;margin:10px 0;background:#0d1117;border:1px solid #30363d;border-radius:8px}
  #chat{flex:1;overflow-y:auto;padding:20px;max-width:900px;width:100%;margin:0 auto;box-sizing:border-box}
  .msg{margin-bottom:16px;padding:12px 16px;border-radius:10px;white-space:pre-wrap;line-height:1.5}
  .user{background:#1f6feb;margin-left:15%}
  .bot{background:#161b22;border:1px solid #30363d;margin-right:10%}
  .stats{font-size:12px;color:#8b949e;margin-top:6px}
  form{display:flex;gap:10px;padding:14px 20px;background:#161b22;border-top:1px solid #30363d;max-width:900px;width:100%;margin:0 auto;box-sizing:border-box}
  input{flex:1;padding:12px;border-radius:8px;border:1px solid #30363d;background:#0d1117;color:#fff;font-size:15px}
  button.send{padding:12px 22px;border-radius:8px;border:none;background:#238636;color:#fff;font-weight:600;cursor:pointer}
</style>
</head>
<body>
<header>
  <div><strong>⚡ pcore-infer v3.0</strong> <span class="badge" id="hw">Lade...</span></div>
  <div>
    <button class="btn-sec" onclick="newChat()">+ Neuer Chat</button>
    <button class="btn-sec" onclick="toggleSetup()">Modelle</button>
  </div>
</header>
<div id="setup">
  <h3>Modell-Profil wählen (1-Klick Download & Start)</h3>
  <p id="dl-status" style="color:#58a6ff;font-size:14px"></p>
  <div id="presets"></div>
</div>
<div id="chat"></div>
<form id="f"><input id="inp" placeholder="Schreib eine Nachricht..." autocomplete="off"/><button class="send">Senden</button></form>
<script>
let history = [];
const chat=document.getElementById('chat'), inp=document.getElementById('inp'), setup=document.getElementById('setup');

async function refreshInfo(){
  const d = await fetch('/api/info').then(r=>r.json());
  document.getElementById('hw').textContent = d.summary + ' | ' + d.p_cores + ' P-Cores';
  document.getElementById('dl-status').textContent = d.status || '';
  if(!d.loaded) setup.style.display='block';
  const pBox = document.getElementById('presets');
  pBox.innerHTML = d.presets.map(p=>`<div class="preset"><span>${p.label}</span><button class="send" onclick="loadPreset('${p.id}')">Laden</button></div>`).join('');
}
function toggleSetup(){ setup.style.display = (setup.style.display==='block') ? 'none' : 'block'; }
async function newChat(){ history=[]; chat.innerHTML=''; await fetch('/api/reset',{method:'POST'}); }
async function loadPreset(id){
  document.getElementById('dl-status').textContent = 'Lade herunter & starte Modell (bitte warten)...';
  const r = await fetch('/api/load_preset?id='+id, {method:'POST'}).then(x=>x.json());
  document.getElementById('dl-status').textContent = r.message;
  if(r.ok){ setup.style.display='none'; refreshInfo(); }
}

document.getElementById('f').onsubmit=async(e)=>{
  e.preventDefault(); const q=inp.value.trim(); if(!q) return; inp.value='';
  history.push({role:'user', content:q});
  chat.innerHTML+=`<div class="msg user">${q.replace(/</g,'&lt;')}</div>`;
  const bot=document.createElement('div'); bot.className='msg bot'; chat.appendChild(bot);
  const t0=performance.now(); let toks=0, full='';
  const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model:'local',stream:true,messages:history})});
  const reader=res.body.getReader(), dec=new TextDecoder();
  while(true){
    const {done,value}=await reader.read(); if(done) break;
    for(const line of dec.decode(value).split('\n')){
      if(!line.startsWith('data: ')||line.includes('[DONE]')) continue;
      try{ const j=JSON.parse(line.slice(6)); const c=j.choices?.[0]?.delta?.content||'';
        if(c){ toks++; full+=c; bot.textContent=full; chat.scrollTop=chat.scrollHeight; }
      }catch{}
    }
  }
  history.push({role:'assistant', content:full});
  const sec=(performance.now()-t0)/1000;
  bot.innerHTML+=`<div class="stats">⚡ ${(toks/Math.max(sec,0.01)).toFixed(1)} tok/s (${toks} Tokens in ${sec.toFixed(1)}s)</div>`;
};
refreshInfo();
</script></body></html>)HTML";

inline bool download_if_missing(const std::string& url, const std::string& dest) {
    namespace fs = std::filesystem;
    if (fs::exists(dest) && fs::file_size(dest) > 1024 * 1024) return true;
    fs::create_directories(fs::path(dest).parent_path());
    std::string cmd = "curl -L --fail --progress-bar -o \"" + dest + "\" \"" + url + "\"";
    return std::system(cmd.c_str()) == 0;
}

inline void start_web_server(InferenceEngine& engine, int port, float conf_threshold) {
    httplib::Server svr;
    std::string status_msg = engine.is_loaded() ? "Bereit" : "Bitte Modell-Profil auswaehlen";

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(kChatHtml, "text/html; charset=utf-8");
    });

    svr.Get("/api/info", [&](const httplib::Request&, httplib::Response& res) {
        const auto& hw = engine.hardware();
        std::ostringstream os;
        os << "{\"p_cores\":" << hw.p_cores
           << ",\"ram_mb\":" << hw.total_ram_mb
           << ",\"loaded\":" << (engine.is_loaded() ? "true" : "false")
           << ",\"status\":\"" << json_escape(status_msg) << "\""
           << ",\"summary\":\"" << json_escape(hw.summary) << "\",\"presets\":[";
        const auto& presets = get_presets();
        for (size_t i = 0; i < presets.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"id\":\"" << presets[i].id << "\",\"label\":\"" << json_escape(presets[i].label) << "\"}";
        }
        os << "]}";
        res.set_content(os.str(), "application/json");
    });

    svr.Post("/api/reset", [&](const httplib::Request&, httplib::Response& res) {
        engine.reset_chat();
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Post("/api/load_preset", [&](const httplib::Request& req, httplib::Response& res) {
        std::string id = req.get_param_value("id");
        for (const auto& p : get_presets()) {
            if (p.id == id) {
                status_msg = "Lade " + p.label + "...";
                bool ok1 = download_if_missing(p.main_url, p.main_file);
                bool ok2 = download_if_missing(p.draft_url, p.draft_file);
                if (!ok1 || !ok2) {
                    status_msg = "Download fehlgeschlagen (Internet/curl pruefen).";
                    res.set_content("{\"ok\":false,\"message\":\"Download fehlgeschlagen.\"}", "application/json");
                    return;
                }
                if (engine.load(p.main_file, p.draft_file, engine.hardware(), 0, true)) {
                    status_msg = "Aktiv: " + p.label;
                    res.set_content("{\"ok\":true,\"message\":\"Modell geladen und bereit!\"}", "application/json");
                } else {
                    status_msg = "Fehler beim Laden in den RAM.";
                    res.set_content("{\"ok\":false,\"message\":\"Fehler beim Laden.\"}", "application/json");
                }
                return;
            }
        }
        res.set_content("{\"ok\":false,\"message\":\"Unbekanntes Profil.\"}", "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\"}]}", "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        if (!engine.is_loaded()) {
            res.status = 503;
            res.set_content("{\"error\":\"Kein Modell geladen. Bitte im Browser auswaehlen.\"}", "application/json");
            return;
        }
        auto messages = extract_messages(req.body);
        if (messages.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"Missing messages\"}", "application/json");
            return;
        }

        res.set_chunked_content_provider("text/event-stream",
            [&engine, messages, conf_threshold](size_t, httplib::DataSink& sink) {
                engine.generate_chat(messages, 512, conf_threshold, false, [&](const std::string& piece) {
                    std::string chunk = "data: {\"choices\":[{\"delta\":{\"content\":\""
                                      + json_escape(piece) + "\"}}]}\n\n";
                    sink.write(chunk.data(), chunk.size());
                });
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
            });
    });

    std::cout << "\n===========================================================\n";
    std::cout << "  pcore-infer v3.0 bereit!\n";
    std::cout << "  Browser-Chat : http://localhost:" << port << "\n";
    std::cout << "  OpenAI-API   : http://localhost:" << port << "/v1\n";
    std::cout << "===========================================================\n";
    svr.listen("127.0.0.1", port);
}

} // namespace pcore
