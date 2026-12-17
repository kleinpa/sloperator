// config.cc — table-driven YAML config loader, dumper, validator, and prompt builder.

#include "config.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <variant>

using json = nlohmann::json;

// Every config key ↔ Config field; dotted keys nest. LoadConfig, DumpConfig and
// ConfigKeys all come from this one table, so nothing is settable in code only.
using Field = std::variant<std::string*, int*, double*, bool*, std::map<std::string, std::string>*, json*>;

static std::vector<std::pair<std::string, Field>> Fields(Config& c) {
  return {{"whisper", &c.whisper}, {"ollama", &c.ollama}, {"piper", &c.piper}, {"pbx", &c.pbx},
          {"model", &c.model}, {"think", &c.think}, {"options", &c.options},
          {"system_prompt", &c.prompt}, {"knowledge", &c.knowledge}, {"directory", &c.directory},
          {"greeting", &c.greeting}, {"fallback", &c.fallback}, {"language", &c.language},
          {"stt_model", &c.stt_model}, {"tts_model", &c.tts_model}, {"tts_speed", &c.tts_speed},
          {"tts_varispeed", &c.tts_varispeed}, {"tts_speaker", &c.tts_speaker}, {"tts_rms", &c.tts_rms},
          {"threads", &c.threads}, {"max_calls", &c.max_calls}, {"history_turns", &c.history_turns},
          {"vad.model", &c.vad.model}, {"vad.prob", &c.vad.prob}, {"vad.threshold", &c.vad.threshold},
          {"vad.silence_ms", &c.vad.silence_ms}, {"vad.min_speech_ms", &c.vad.min_speech_ms},
          {"vad.max_speech_s", &c.vad.max_speech_s}, {"knowledge_intro", &c.knowledge_intro},
          {"transfer_intro", &c.transfer_intro}, {"transfer_say", &c.transfer_say}, {"cues", &c.cues},
          {"keep_alive", &c.keep_alive}, {"llm_timeout_s", &c.llm_timeout_s},
          {"service_timeout_s", &c.service_timeout_s}, {"chunk_first_words", &c.chunk_first_words},
          {"chunk_words", &c.chunk_words}, {"cue_db", &c.cue_db}, {"max_call_s", &c.max_call_s}};
}

static json::json_pointer Ptr(std::string k) {
  std::replace(k.begin(), k.end(), '.', '/');
  return json::json_pointer("/" + k);
}

// YAML → JSON; quoted scalars stay strings ("0042"), plain ones get typed.
static json ToJson(const YAML::Node& n) {
  if (n.IsMap()) {
    json j = json::object();
    for (auto kv : n) j[kv.first.as<std::string>()] = ToJson(kv.second);
    return j;
  }
  if (n.IsSequence()) {
    json j = json::array();
    for (auto v : n) j.push_back(ToJson(v));
    return j;
  }
  if (!n.IsScalar()) return nullptr;
  if (n.Tag() == "!") return n.as<std::string>();
  try { return n.as<long>(); } catch (...) {}
  try { return n.as<double>(); } catch (...) {}
  try { return n.as<bool>(); } catch (...) {}
  return n.as<std::string>();
}

static std::string Str(const json& v) { return v.is_string() ? v.get<std::string>() : v.dump(); }

std::vector<std::string> LoadConfig(Config& cfg, const std::string& text) {
  json y;
  try {
    y = ToJson(YAML::Load(text));
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(std::string("YAML parse error: ") + e.what());
  }
  if (!y.is_object()) y = json::object();
  auto fields = Fields(cfg);
  for (auto& [k, f] : fields) {
    auto p = Ptr(k);
    if (!y.contains(p) || y[p].is_null()) continue;
    try {
      std::visit([&](auto* d) {
        using T = std::decay_t<decltype(*d)>;
        auto& v = y[p];
        if constexpr (std::is_same_v<T, std::string>) {
          *d = Str(v);
        } else if constexpr (std::is_same_v<T, json>) {
          if (v.is_object() && d->is_object()) d->update(v);
          else *d = v;
        } else if constexpr (std::is_same_v<T, std::map<std::string, std::string>>) {
          if (!v.is_object()) throw std::runtime_error("expected a map");
          for (auto& [a, b] : v.items()) (*d)[a] = Str(b);
        } else {
          *d = v.get<T>();
        }
      }, f);
    } catch (const std::exception& e) {
      throw std::runtime_error("invalid value for '" + k + "': " + e.what());
    }
  }

  std::vector<std::string> unknown;  // typos, or keys from an older schema
  std::function<void(const json&, std::string)> walk = [&](const json& j, std::string at) {
    for (auto& [k, v] : j.items()) {
      auto key = at + k;
      if (std::any_of(fields.begin(), fields.end(), [&](auto& f) { return f.first == key; })) continue;
      if (v.is_object()) walk(v, key + ".");
      else unknown.push_back(key);
    }
  };
  walk(y, "");
  return unknown;
}

std::string ValidateConfig(const Config& cfg, int max_calls_limit) {
  if (cfg.max_calls < 1 || cfg.max_calls > max_calls_limit)
    return "max_calls must be in [1, " + std::to_string(max_calls_limit) + "]";
  if (cfg.tts_speed <= 0) return "tts_speed must be > 0";
  if (cfg.tts_varispeed <= 0) return "tts_varispeed must be > 0";
  if (cfg.tts_rms <= 0) return "tts_rms must be > 0";
  if (cfg.threads < 1) return "threads must be >= 1";
  if (cfg.llm_timeout_s < 1) return "llm_timeout_s must be >= 1";
  if (cfg.service_timeout_s < 1) return "service_timeout_s must be >= 1";
  if (cfg.max_call_s < 0) return "max_call_s must be >= 0";
  if (cfg.history_turns < 0) return "history_turns must be >= 0";
  return "";
}

std::string DumpConfig(const Config& cfg) {
  Config copy = cfg;
  json j;
  for (auto& [k, f] : Fields(copy)) {
    std::visit([&, k = k](auto* d) {
      if constexpr (std::is_same_v<std::decay_t<decltype(*d)>, json>) {
        if (!d->is_null()) j[Ptr(k)] = *d;
      } else {
        j[Ptr(k)] = *d;
      }
    }, f);
  }
  return j.dump(2);  // JSON is YAML: feeds straight back into --config_file
}

std::vector<std::string> ConfigKeys() {
  Config dummy;
  std::vector<std::string> k;
  for (auto& [n, _] : Fields(dummy)) k.push_back(n);
  return k;
}

std::string SystemPrompt(const Config& cfg) {
  std::string p = cfg.prompt;
  if (!cfg.knowledge.empty())
    p += "\n\n" + cfg.knowledge_intro + "\n" + cfg.knowledge;
  if (!cfg.directory.empty()) {
    p += "\n\n" + cfg.transfer_intro;
    for (auto& [d, _] : cfg.directory) p += " " + d + ",";
    p.back() = '.';
  }
  return p;
}
