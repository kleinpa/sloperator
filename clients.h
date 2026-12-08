#pragma once
// clients.h — injectable AI/audio interfaces (no PJSIP dependency).

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "config.h"

struct AsrClient {
  virtual ~AsrClient() = default;
  virtual std::string Transcribe(const std::vector<int16_t>& pcm) = 0;  // "" on failure
};

struct TtsClient {
  virtual ~TtsClient() = default;
  virtual std::vector<int16_t> Synthesize(const std::string& text) = 0;  // kAudioRate PCM
};

struct LlmReply {
  std::string text, transfer;  // transfer = department
  int status = 200;            // HTTP status (0 = unreachable)
};

struct LlmClient {
  virtual ~LlmClient() = default;
  // Streams sentences to `say`; it returns false to abort.
  virtual LlmReply Chat(const nlohmann::json& messages,
                        std::function<bool(const std::string&)> say) = 0;
  virtual void Cancel() {}  // any thread: abort in-flight and future Chats
};

// Voice activity: feed 20 ms frames; true when `utt` holds a full utterance.
struct VadEngine {
  virtual ~VadEngine() = default;
  virtual bool Push(const int16_t* s, int n, std::vector<int16_t>& utt) = 0;
  virtual void Reset() = 0;
};

// Factories (defined in sherpa.cc, wyoming.cc, ollama.cc).
std::unique_ptr<VadEngine> MakeVad(const Config& cfg);
std::unique_ptr<VadEngine> MakeSileroVad(const VadParams& params);
std::vector<int16_t> ReadWav(const std::string& path);  // any rate → kAudioRate

std::unique_ptr<AsrClient> MakeAsr(const Config& cfg);
std::unique_ptr<AsrClient> MakeSherpaAsr(const std::string& model_dir, int threads = 4);
std::unique_ptr<AsrClient> MakeWyomingAsrClient(const Config& cfg);

std::unique_ptr<TtsClient> MakeTts(const Config& cfg);
std::unique_ptr<TtsClient> MakeSherpaTts(const std::string& model_dir, int threads = 4,
                                         double speed = 1.0, int speaker = 0);
std::unique_ptr<TtsClient> MakeWyomingTtsClient(const Config& cfg);

std::unique_ptr<LlmClient> MakeOllamaClient(const Config& cfg);
