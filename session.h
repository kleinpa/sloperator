#pragma once
// session.h — per-call VAD → ASR → LLM → TTS pipeline, musical cues, and Warmup.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "clients.h"
#include "config.h"

// Musical cues (answer, heard, listening, thinking, transfer), levelled to cfg.tts_rms + cfg.cue_db.
std::map<std::string, std::vector<int16_t>> BuildCues(const Config& cfg);

// Result of Warmup(): synthesized greeting + joinable background LLM-retry thread (if any).
class WarmupHandle {
 public:
  WarmupHandle() = default;
  ~WarmupHandle();
  WarmupHandle(const WarmupHandle&) = delete;
  WarmupHandle& operator=(const WarmupHandle&) = delete;

  std::vector<int16_t> greeting_pcm;

  void StartRetry(Config cfg, int initial_status);
  void Stop();

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread thread_;
};

// Loads models, synthesizes greeting, and warms the LLM (retrying/pulling in the
// background if Ollama is down or lacks the model).
std::unique_ptr<WarmupHandle> Warmup(const Config& cfg);

// One call's pipeline thread.
class Session {
 public:
  using TransferFn = std::function<void(const std::string& ext)>;

  Session(const Config& cfg, std::vector<int16_t> greeting_pcm, std::string caller,
          TransferFn transfer, std::unique_ptr<AsrClient> asr, std::unique_ptr<TtsClient> tts,
          std::unique_ptr<LlmClient> llm, std::unique_ptr<VadEngine> vad = nullptr);
  ~Session();
  Session(const Session&) = delete;

  void Start();
  void Stop();  // hangup: ends the pipeline, aborting any LLM request
  void ProcessRxFrame(const int16_t* s, int n);  // PJSIP audio thread

  AudioQueue audio_out;
  std::atomic_bool active{true};

 private:
  void Run();
  void Say(const std::string& text);
  void Cue(const std::string& name);  // unless cfg_.cues is false
  void Thinking(bool on);             // beeps whenever playback runs dry
  nlohmann::json Messages() const;

  Config cfg_;
  std::vector<int16_t> greeting_pcm_;
  std::map<std::string, std::vector<int16_t>> cues_;
  std::string caller_;
  TransferFn transfer_;
  std::unique_ptr<AsrClient> asr_;
  std::unique_ptr<TtsClient> tts_;
  std::unique_ptr<LlmClient> llm_;
  std::unique_ptr<VadEngine> vad_;
  nlohmann::json history_ = nlohmann::json::array();
  std::thread thread_;
  std::queue<std::vector<int16_t>> pending_;
  std::mutex mu_;
  std::condition_variable cv_;
};
