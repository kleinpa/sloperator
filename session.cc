// session.cc — musical cues, Warmup, and per-call Session pipeline.

#include "session.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "absl/log/log.h"

#define CPPHTTPLIB_NO_EXCEPTIONS
#include "httplib.h"

using json = nlohmann::json;

// ── Audio cues ────────────────────────────────────────────────────────────────
// A major throughout, one soft bell timbre, levels in dB relative to speech.

namespace {

struct Note {
  int semi;
  float at_ms, ms;
};  // semitones from A4 (440 Hz)

// Bell: partials 1-3, higher ones dying faster; 3 ms attack, raised-cosine tail
// to exactly zero (no clicks). Notes may overlap and ring into each other.
std::vector<int16_t> Bell(const Config& cfg, std::initializer_list<Note> notes, float db) {
  auto at = [](float ms) { return size_t(ms * kAudioRate / 1000); };
  size_t n = 0;
  for (auto& x : notes) n = std::max(n, at(x.at_ms + x.ms));
  std::vector<float> mix(n);
  for (auto& x : notes) {
    float hz = 440 * std::pow(2.f, x.semi / 12.f), T = x.ms / 1000;
    size_t len = at(x.ms), tail = std::min(len, at(10)), a = at(3);
    for (size_t i = 0; i < len; i++) {
      float t = float(i) / kAudioRate, s = 0;
      for (int k = 1; k <= 3; k++)
        s += std::pow(.3f, k - 1) * std::exp(-4 * k * t / T) * std::sin(2 * M_PI * k * hz * t);
      float env = std::min(1.f, float(i) / a);
      if (i + tail >= len) env *= .5f * (1 + std::cos(M_PI * (i + tail - len + 1) / tail));
      mix[at(x.at_ms) + i] += s * env;
    }
  }
  double e = 0;
  for (float x : mix) e += x * x;
  if (e <= 0) return std::vector<int16_t>(n);
  float g = float(cfg.tts_rms) * std::pow(10.f, (float(cfg.cue_db) + db) / 20) / float(std::sqrt(e / n));
  std::vector<int16_t> v(n);
  for (size_t i = 0; i < n; i++) v[i] = int16_t(std::clamp(mix[i] * g, -29000.f, 29000.f));
  return v;
}

int WarmLlm(const Config& cfg) {
  return MakeOllamaClient(cfg)
      ->Chat({{{"role", "system"}, {"content", SystemPrompt(cfg)}},
              {{"role", "user"}, {"content", "Hi."}}},
             [](const std::string&) { return false; })
      .status;
}

}  // namespace

std::map<std::string, std::vector<int16_t>> BuildCues(const Config& cfg) {
  std::map<std::string, std::vector<int16_t>> m = {
      {"answer", Bell(cfg, {{0, 0, 400}, {4, 90, 400}, {7, 180, 400}, {12, 270, 500}}, 0)},
      {"heard", Bell(cfg, {{7, 0, 140}, {0, 70, 220}}, -9)},
      {"listening", Bell(cfg, {{12, 0, 160}, {16, 70, 220}}, -6)},
      {"transfer", Bell(cfg, {{12, 0, 400}, {7, 100, 400}, {4, 200, 400}, {0, 300, 550}}, -3)},
  };
  // Thinking: one soft arpeggio note per 600 ms, note last, so a short gap
  // stays silent; the loop restarts each gap.
  for (int semi : {-12, -8, -5, -8}) {
    auto note = Bell(cfg, {{semi, 0, 180}}, -14);
    auto& t = m["thinking"];
    t.resize(t.size() + kAudioRate * 600 / 1000 - note.size());
    t.insert(t.end(), note.begin(), note.end());
  }
  return m;
}

// ── Warmup ────────────────────────────────────────────────────────────────────

WarmupHandle::~WarmupHandle() { Stop(); }

void WarmupHandle::Stop() {
  {
    std::lock_guard l(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void WarmupHandle::StartRetry(Config cfg, int initial_status) {
  thread_ = std::thread([this, cfg = std::move(cfg), st = initial_status]() mutable {
    for (int wait = 2; st != 200; wait = std::min(wait * 2, 60)) {
      {
        std::unique_lock l(mu_);
        if (cv_.wait_for(l, std::chrono::seconds(wait), [&] { return stop_; })) return;
      }
      if (st == 404) {
        LOG(WARNING) << "[warmup] pulling " << cfg.model << " (may take minutes)";
        httplib::Client cli(cfg.ollama);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(3600);
        auto res = cli.Post("/api/pull", json{{"model", cfg.model}, {"stream", false}}.dump(),
                            "application/json");
        if (!res) {
          LOG(ERROR) << "[warmup] pull failed: " << httplib::to_string(res.error());
        } else if (res->status != 200) {
          LOG(ERROR) << "[warmup] pull HTTP " << res->status << ": " << res->body;
        }
      }
      {
        std::lock_guard l(mu_);
        if (stop_) return;
      }
      st = WarmLlm(cfg);
    }
    LOG(INFO) << "[warmup] llm ready";
  });
}

std::unique_ptr<WarmupHandle> Warmup(const Config& cfg) {
  auto handle = std::make_unique<WarmupHandle>();
  auto t0 = std::chrono::steady_clock::now();
  auto ms = [&] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  handle->greeting_pcm = Varispeed(MakeTts(cfg)->Synthesize(cfg.greeting), cfg.tts_varispeed);
  Normalize(handle->greeting_pcm, cfg.tts_rms);
  LOG(INFO) << "[warmup] tts " << ms() << " ms";

  MakeAsr(cfg)->Transcribe(std::vector<int16_t>(kAudioRate / 2));
  LOG(INFO) << "[warmup] stt " << ms() << " ms";

  // Loads the model and caches the system-prompt prefix (aborts at the first
  // sentence). If Ollama is down or lacks the model, keep at it in the
  // background, pulling on 404, so SIP still opens and calls get the fallback.
  if (int st = WarmLlm(cfg); st == 200) {
    LOG(INFO) << "[warmup] llm " << ms() << " ms";
  } else {
    handle->StartRetry(cfg, st);
  }
  return handle;
}

// ── Session ───────────────────────────────────────────────────────────────────

Session::Session(const Config& cfg, std::vector<int16_t> greeting_pcm, std::string caller,
                 TransferFn transfer, std::unique_ptr<AsrClient> asr,
                 std::unique_ptr<TtsClient> tts, std::unique_ptr<LlmClient> llm,
                 std::unique_ptr<VadEngine> vad)
    : cfg_(cfg),
      greeting_pcm_(std::move(greeting_pcm)),
      cues_(cfg_.cues ? BuildCues(cfg_) : std::map<std::string, std::vector<int16_t>>{}),
      caller_(std::move(caller)),
      transfer_(std::move(transfer)),
      asr_(std::move(asr)),
      tts_(std::move(tts)),
      llm_(std::move(llm)),
      vad_(vad ? std::move(vad) : MakeVad(cfg_)) {}

void Session::Stop() {
  active = false;
  cv_.notify_all();
  llm_->Cancel();
}

Session::~Session() {
  Stop();
  if (thread_.joinable()) thread_.join();
}

void Session::Start() {
  Cue("answer");
  if (!greeting_pcm_.empty()) {
    audio_out.Push(greeting_pcm_);
    history_.push_back({{"role", "assistant"}, {"content", cfg_.greeting}});
  }
  Cue("listening");
  thread_ = std::thread([this] { Run(); });
}

void Session::ProcessRxFrame(const int16_t* s, int n) {
  std::vector<int16_t> utt;
  if (audio_out.Busy()) return vad_->Reset();  // half-duplex: deaf while speaking/thinking
  if (!vad_->Push(s, n, utt)) return;
  {
    std::lock_guard l(mu_);
    pending_.push(std::move(utt));
  }
  cv_.notify_one();
}

void Session::Cue(const std::string& name) {
  if (!cfg_.cues) return;
  if (auto it = cues_.find(name); it != cues_.end()) audio_out.Push(it->second);
}

void Session::Thinking(bool on) {
  if (!on || !cfg_.cues) {
    audio_out.SetFiller({});
    return;
  }
  if (auto it = cues_.find("thinking"); it != cues_.end()) audio_out.SetFiller(it->second);
}

void Session::Say(const std::string& text) {
  LOG(INFO) << caller_ << " [tts] " << text;
  auto pcm = Varispeed(tts_->Synthesize(text), cfg_.tts_varispeed);
  Normalize(pcm, cfg_.tts_rms);
  audio_out.Push(pcm);
}

json Session::Messages() const {
  json m = {{{"role", "system"}, {"content", SystemPrompt(cfg_)}}};
  size_t keep = 2 * size_t(cfg_.history_turns), n = history_.size();
  for (size_t i = n > keep ? n - keep : 0; i < n; i++) m.push_back(history_[i]);
  return m;
}

void Session::Run() {
  while (true) {
    std::vector<int16_t> pcm;
    {
      std::unique_lock l(mu_);
      cv_.wait(l, [&] { return !pending_.empty() || !active; });
      if (!active) return;
      pcm = std::move(pending_.front());
      pending_.pop();
    }
    Cue("heard");
    Thinking(true);
    std::string text = asr_->Transcribe(pcm);
    Thinking(false);
    LOG(INFO) << caller_ << " [stt] " << pcm.size() * 1000 / kAudioRate << " ms → \"" << text << '"';
    if (text.empty()) continue;
    history_.push_back({{"role", "user"}, {"content", text}});

    Thinking(true);  // beeps fill any gap until the reply is fully generated
    bool spoke = false;
    auto r = llm_->Chat(Messages(), [&](const std::string& s) {
      if (!active) return false;
      Say(s);
      spoke = true;
      return active.load();
    });
    Thinking(false);
    if (!active) return;
    if (!spoke && r.transfer.empty()) Say(r.text = cfg_.fallback);  // never leave the caller in silence
    history_.push_back({{"role", "assistant"}, {"content", r.text}});

    auto it = cfg_.directory.find(r.transfer);
    if (it != cfg_.directory.end() && transfer_) {
      if (auto t = cfg_.transfer_say; !spoke && !t.empty()) {
        if (auto at = t.find("{}"); at != std::string::npos) t.replace(at, 2, it->first);
        Say(t);
      }
      Cue("transfer");
      while (active && audio_out.Size()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
      if (!active) return;
      LOG(INFO) << caller_ << " [call] transfer " << it->first << " → " << it->second;
      transfer_(it->second);
      active = false;
      return;
    }
    if (!r.transfer.empty()) LOG(WARNING) << caller_ << " [call] unknown department: " << r.transfer;
    Cue("listening");
  }
}
