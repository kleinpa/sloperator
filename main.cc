// main.cc — flags + config, warm up services, then run the PJSIP event loop.

#include <atomic>
#include <csignal>
#include <fstream>
#include <iostream>
#include <sstream>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/usage.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "config.h"
#include "session.h"
#include "sip.h"

ABSL_FLAG(std::string, config_file, "", "YAML config (see bot_config.yaml)");
ABSL_FLAG(std::string, whisper, "", "Wyoming STT host:port (overrides config)");
ABSL_FLAG(std::string, ollama, "", "Ollama URL (overrides config)");
ABSL_FLAG(std::string, piper, "", "Wyoming TTS host:port (overrides config)");
ABSL_FLAG(std::string, pbx, "", "SIP host for transfers (overrides config)");
ABSL_FLAG(int, port, 5060, "SIP UDP listen port");
ABSL_FLAG(std::string, public_addr, "", "Public IP for SDP/Contact (NAT)");
ABSL_FLAG(bool, print_config, false, "Print the effective config (defaults + file + flags) and exit");

static std::atomic_bool g_running{true};

int main(int argc, char* argv[]) {
  for (int s : {SIGINT, SIGTERM}) std::signal(s, [](int) { g_running = false; });
  std::signal(SIGPIPE, SIG_IGN);
  absl::SetProgramUsageMessage("sloperator: SIP voice receptionist (sherpa-onnx/Wyoming + Ollama).");
  absl::ParseCommandLine(argc, argv);
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kInfo);
  absl::InitializeLog();

  Config cfg;
  if (auto f = absl::GetFlag(FLAGS_config_file); !f.empty()) {
    std::ifstream in(f);
    if (!in.is_open()) LOG(FATAL) << "[config] cannot open " << f;
    std::stringstream ss;
    ss << in.rdbuf();
    try {
      for (auto& k : LoadConfig(cfg, ss.str())) LOG(WARNING) << "[config] unknown key: " << k;
    } catch (const std::exception& e) {
      LOG(FATAL) << "[config] " << f << ": " << e.what();
    }
  }
  for (auto [flag, v] : std::initializer_list<std::pair<absl::Flag<std::string>*, std::string*>>{
           {&FLAGS_whisper, &cfg.whisper},
           {&FLAGS_ollama, &cfg.ollama},
           {&FLAGS_piper, &cfg.piper},
           {&FLAGS_pbx, &cfg.pbx}}) {
    if (auto s = absl::GetFlag(*flag); !s.empty()) *v = s;
  }

  if (auto err = ValidateConfig(cfg, PJSUA_MAX_CALLS - 1); !err.empty()) {
    LOG(FATAL) << "[config] " << err;
  }
  if (absl::GetFlag(FLAGS_print_config)) return std::cout << DumpConfig(cfg) << "\n", 0;

  LOG(INFO) << "stt=" << (cfg.stt_model.empty() ? cfg.whisper : cfg.stt_model)
            << " llm=" << cfg.ollama << " (" << cfg.model << ")"
            << " tts=" << (cfg.tts_model.empty() ? cfg.piper : cfg.tts_model);

  auto warmup = Warmup(cfg);  // before SIP opens: no cold first call, greeting ready

  pj::Endpoint ep;
  try {
    ep.libCreate();
    pj::EpConfig ep_cfg;
    // pjsua lets every call through so onIncomingCall can refuse past max_calls itself.
    ep_cfg.uaConfig.maxCalls = PJSUA_MAX_CALLS;
    ep_cfg.logConfig.level = ep_cfg.logConfig.consoleLevel = 3;
    ep_cfg.medConfig.clockRate = ep_cfg.medConfig.sndClockRate = kAudioRate;
    ep_cfg.medConfig.noVad = true;
    ep_cfg.medConfig.ecTailLen = 0;
    ep.libInit(ep_cfg);

    pj::TransportConfig tc;
    tc.port = absl::GetFlag(FLAGS_port);
    tc.publicAddress = absl::GetFlag(FLAGS_public_addr);
    ep.transportCreate(PJSIP_TRANSPORT_UDP, tc);
    try { ep.transportCreate(PJSIP_TRANSPORT_UDP6, tc); } catch (...) {}
    ep.libStart();
    ep.audDevManager().setNullDev();
    // G.722 only. The codec ID uses its 16 kHz audio clock, not the 8 kHz RTP clock.
    ep.codecSetPriority("G722/16000", 255);
    ep.codecSetPriority("PCMU/8000", 0);
    ep.codecSetPriority("PCMA/8000", 0);

    pj::AccountConfig ac;
    ac.idUri = "sip:bot@0.0.0.0";
    BotAccount account(cfg, warmup->greeting_pcm);
    account.create(ac);
    LOG(INFO) << "listening on UDP " << tc.port;
    while (g_running) ep.libHandleEvents(100);

    warmup->Stop();
    ep.hangupAllCalls();
    ep.libHandleEvents(200);
    account.shutdown();
    account.DrainCleanup();
    ep.libDestroy();
  } catch (pj::Error& e) {
    warmup->Stop();
    LOG(FATAL) << e.info();
  }
}
