// ollama.cc — Ollama /api/chat client (NDJSON streaming + optional transfer_call tool).

#include <mutex>

#include "absl/log/log.h"
#include "clients.h"

#define CPPHTTPLIB_NO_EXCEPTIONS
#include "httplib.h"

using json = nlohmann::json;

namespace {

// Safe JSON getters that never throw on null or unexpected field types.
std::string GetString(const json& obj, const char* key) {
  if (!obj.is_object()) return "";
  auto it = obj.find(key);
  return (it != obj.end() && it->is_string()) ? it->get<std::string>() : "";
}

const json* GetObject(const json& obj, const char* key) {
  if (!obj.is_object()) return nullptr;
  auto it = obj.find(key);
  return (it != obj.end() && it->is_object()) ? &(*it) : nullptr;
}

const json* GetArray(const json& obj, const char* key) {
  if (!obj.is_object()) return nullptr;
  auto it = obj.find(key);
  return (it != obj.end() && it->is_array()) ? &(*it) : nullptr;
}

struct OllamaClient : LlmClient {
  Config cfg;
  std::mutex mu;
  httplib::Client* live = nullptr;  // in-flight request, for Cancel()
  bool stopped = false;

  explicit OllamaClient(const Config& c) : cfg(c) {}

  void Cancel() override {
    std::lock_guard l(mu);
    stopped = true;
    if (live) live->stop();  // also aborts prompt processing, before any token
  }

  LlmReply Chat(const json& messages, std::function<bool(const std::string&)> say) override {
    json req = {{"model", cfg.model}, {"messages", messages}, {"options", cfg.options},
                {"stream", true}, {"keep_alive", cfg.keep_alive}};
    if (!cfg.think.is_null()) req["think"] = cfg.think;
    if (!cfg.directory.empty()) {
      json depts = json::array();
      for (auto& [d, _] : cfg.directory) depts.push_back(d);
      json params = {{"type", "object"}, {"required", json::array({"department"})},
                     {"properties", {{"department", {{"type", "string"}, {"enum", depts}}}}}};
      req["tools"] = json::array({{{"type", "function"},
                                   {"function", {{"name", "transfer_call"},
                                                 {"description", "Transfer the caller to a department."},
                                                 {"parameters", params}}}}});
    }

    LlmReply r;
    std::string line, buf, last_error;
    bool go = true, first = true;
    auto emit = [&](const std::string& s) {
      if (go) {
        go = say(s);
        first = false;
      }
    };

    httplib::Client cli(cfg.ollama);
    cli.set_connection_timeout(5);
    cli.set_read_timeout(cfg.llm_timeout_s);
    {
      std::lock_guard l(mu);
      if (stopped) return r;
      live = &cli;
    }

    httplib::Request q;
    q.method = "POST";
    q.path = "/api/chat";
    q.body = req.dump();
    q.headers = {{"Content-Type", "application/json"}};
    q.content_receiver = [&](const char* d, size_t n, uint64_t, uint64_t) {
      for (line.append(d, n); go;) {  // NDJSON lines may straddle chunks
        auto nl = line.find('\n');
        if (nl == std::string::npos) break;
        json j = json::parse(line.substr(0, nl), nullptr, false);
        line.erase(0, nl + 1);
        if (!j.is_object()) continue;
        if (auto err_s = GetString(j, "error"); !err_s.empty()) {
          last_error = err_s;
          LOG(ERROR) << "[llm] " << err_s;
          continue;
        }
        if (const json* m = GetObject(j, "message")) {
          if (const json* calls = GetArray(*m, "tool_calls")) {
            for (const auto& t : *calls) {
              const json* f = GetObject(t, "function");
              if (f && GetString(*f, "name") == "transfer_call") {
                if (const json* args = GetObject(*f, "arguments")) {
                  if (auto dept = GetString(*args, "department"); !dept.empty()) r.transfer = dept;
                }
              }
            }
          }
          std::string c = GetString(*m, "content");
          if (!c.empty()) {
            r.text += c;
            buf += c;
            for (auto& s : SplitSentences(buf, first ? cfg.chunk_first_words : cfg.chunk_words, cfg.chunk_words))
              emit(s);
          }
        }
      }
      return go;
    };

    httplib::Response res;
    httplib::Error err;
    bool sent = cli.send(q, res, err);
    {
      std::lock_guard l(mu);
      live = nullptr;
      if (stopped) return r;
    }

    r.status = res.status;
    if (!sent && go) {
      LOG(ERROR) << "[llm] " << httplib::to_string(err);
      return r;
    }
    if (res.status != 200) {
      if (last_error.empty()) {
        std::string raw = !line.empty() ? line : res.body;
        json e = json::parse(raw, nullptr, false);
        last_error = GetString(e, "error");
        if (last_error.empty()) last_error = raw;
      }
      LOG(ERROR) << "[llm] HTTP " << res.status << ": " << last_error;
      return r;  // never emit error bodies as spoken text
    }

    if (auto s = CleanSentence(buf); !s.empty()) emit(s);
    return r;
  }
};

}  // namespace

std::unique_ptr<LlmClient> MakeOllamaClient(const Config& cfg) {
  return std::make_unique<OllamaClient>(cfg);
}
