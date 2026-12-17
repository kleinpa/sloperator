#pragma once
// config.h — YAML-backed Config struct, loading, validation, and prompt assembly.

#include <nlohmann/json.hpp>

#include <map>
#include <string>
#include <vector>

#include "chatbot_lib.h"

struct Config {
  std::string whisper = "whisper:10300", ollama = "http://ollama:11434",
              piper = "piper:10200", pbx;
  std::string model = "qwen3:4b-instruct", language = "en",
              greeting = "Hello, how can I help you?",
              fallback = "Sorry, I'm having trouble right now. Please try again in a moment.",
              prompt = "You are a helpful voice assistant answering a phone call. "
                       "Reply in one to three short, plain spoken sentences: no "
                       "lists, markdown or emoji. If you don't know, say so.",
              knowledge,                          // facts appended to prompt
              knowledge_intro = "Facts (use only these; never invent details):",
              transfer_intro = "To connect the caller to a department, call transfer_call. Departments:",
              transfer_say = "Connecting you to {} now.";  // {} = department
  std::map<std::string, std::string> directory;  // department → extension
  nlohmann::json options = {{"temperature", 0.3}, {"top_p", 0.8},
                            {"top_k", 20}, {"num_ctx", 4096}};
  nlohmann::json think;            // null = don't send
  nlohmann::json keep_alive = -1;  // Ollama: -1 = never unload
  int llm_timeout_s = 120, service_timeout_s = 30;
  int max_call_s = 600;            // hang up after this long; 0 = never
  bool cues = true;                // chimes and thinking beeps
  double cue_db = -6;              // cue loudness relative to speech (tts_rms)
  int chunk_first_words = 0, chunk_words = 0;  // >0: TTS may break at , ; : (sooner, choppier)
  std::string stt_model, tts_model;  // sherpa model dirs; empty = Wyoming
  double tts_speed = 1;               // tempo only (pitch kept)
  double tts_varispeed = 1;          // tempo + pitch; 0.726 = old derpy voice
  int tts_speaker = 0;               // multi-voice models (Kokoro)
  int max_calls = 4, history_turns = 8, threads = 4;  // threads: in-process models
  double tts_rms = 4000;  // speech loudness, ~-18 dBFS
  VadParams vad;
};

// Merges YAML text into `cfg` (throws std::runtime_error on parse/type errors);
// returns unknown keys.
std::vector<std::string> LoadConfig(Config& cfg, const std::string& yaml);
// Checks semantic bounds (max_calls, timeouts, speeds, etc.); returns error or "".
std::string ValidateConfig(const Config& cfg, int max_calls_limit = 31);
std::string DumpConfig(const Config& cfg);  // effective config, loadable by LoadConfig
std::vector<std::string> ConfigKeys();      // every settable key ("vad.model", ...)
// Full system prompt: prompt + knowledge + transfer instructions.
std::string SystemPrompt(const Config& cfg);
