// test_clients.cc — unit tests for Config, BuildCues, OllamaClient, and Wyoming clients.

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <fstream>
#include <regex>
#include <thread>

#include "clients.h"
#include "config.h"
#include "session.h"

using json = nlohmann::json;

// ── Config ────────────────────────────────────────────────────────────────────

TEST(Config, LoadsTypesDirectoryAndPrompt) {
  Config cfg;
  LoadConfig(cfg, R"(
model: m
think: false
knowledge: Open 9 to 5.
directory: {Peter: 2111, Clock: "0042"}
vad: {threshold: 120}
options: {num_ctx: 2048, temperature: 0.5, stop: "x"}
)");
  EXPECT_EQ(cfg.model, "m");
  EXPECT_EQ(cfg.think, false);
  EXPECT_EQ(cfg.directory.at("Clock"), "0042");
  EXPECT_EQ(cfg.vad.threshold, 120);
  EXPECT_EQ(cfg.vad.silence_ms, VadParams{}.silence_ms);
  EXPECT_TRUE(cfg.options["num_ctx"].is_number_integer());  // Ollama rejects 2048.0
  EXPECT_EQ(cfg.options["temperature"], 0.5);
  EXPECT_EQ(cfg.options["top_k"], 20);  // defaults kept
  auto p = SystemPrompt(cfg);
  EXPECT_NE(p.find("Open 9 to 5."), std::string::npos);
  EXPECT_NE(p.find("Departments: Clock, Peter."), std::string::npos);
}

TEST(Config, ReportsUnknownKeys) {
  Config cfg;
  auto u = LoadConfig(cfg, "greeting_prompt: old schema\nvad: {treshold: 1, silence_ms: 300}\noptions: {anything: 1}\n");
  EXPECT_EQ(u, (std::vector<std::string>{"greeting_prompt", "vad.treshold"}));
  EXPECT_EQ(cfg.vad.silence_ms, 300);
}

TEST(Config, RejectsWrongTypesAndInvalidBounds) {
  Config cfg;
  EXPECT_THROW(LoadConfig(cfg, "max_calls: not_a_number\n"), std::runtime_error);
  EXPECT_THROW(LoadConfig(cfg, "directory: [a, b]\n"), std::runtime_error);

  Config bad;
  bad.max_calls = 0;
  EXPECT_FALSE(ValidateConfig(bad).empty());
  bad = {};
  bad.tts_varispeed = 0;
  EXPECT_FALSE(ValidateConfig(bad).empty());
  bad = {};
  bad.max_call_s = -1;
  EXPECT_FALSE(ValidateConfig(bad).empty());
  EXPECT_TRUE(ValidateConfig(Config{}).empty());
}

TEST(Config, DumpLoadsBackIdentically) {
  Config cfg;
  LoadConfig(cfg, "pbx: pbx.lan\ntts_varispeed: 0.726\ndirectory: {Clock: \"0042\"}\nthink: false\nvad: {prob: 0.4}\n");
  auto dump = DumpConfig(cfg);
  Config roundtrip;
  EXPECT_TRUE(LoadConfig(roundtrip, dump).empty());
  EXPECT_EQ(DumpConfig(roundtrip), dump);
  EXPECT_EQ(roundtrip.directory.at("Clock"), "0042");
}

// The example config is the reference: every key documented, all of it valid.
TEST(Config, ExampleDocumentsEveryKey) {
  std::ifstream f(std::string(getenv("TEST_SRCDIR")) + "/" + getenv("BOT_CONFIG"));
  std::string text((std::istreambuf_iterator<char>(f)), {});
  ASSERT_FALSE(text.empty());
  for (auto& k : ConfigKeys()) {
    auto leaf = k.substr(k.rfind('.') + 1);
    EXPECT_TRUE(std::regex_search(text, std::regex("(^|\\n)[ #]*" + leaf + ":"))) << k << " undocumented";
  }
  Config cfg;
  EXPECT_EQ(LoadConfig(cfg, text), std::vector<std::string>{});
  EXPECT_TRUE(ValidateConfig(cfg).empty());
}

// ── Cues ──────────────────────────────────────────────────────────────────────

// Every cue fades in and out to silence (no clicks) and tracks tts_rms + cue_db.
TEST(Cues, ClickFreeAndTracksConfig) {
  Config cfg;
  auto cues = BuildCues(cfg);
  for (auto& [name, v] : cues) {
    ASSERT_FALSE(v.empty()) << name;
    EXPECT_LT(std::abs(v.front()), 100) << name;
    EXPECT_LT(std::abs(v.back()), 100) << name;
    for (size_t i = 1; i < v.size(); i++)
      ASSERT_LT(std::abs(v[i] - v[i - 1]), 6000) << name << " jumps at " << i;
  }
  double db = 20 * std::log10(RmsEnergy(cues.at("answer").data(), cues.at("answer").size()) / cfg.tts_rms);
  EXPECT_NEAR(db, cfg.cue_db, 0.5);

  cfg.cue_db = -12;
  auto quieter = BuildCues(cfg);
  double db2 = 20 * std::log10(RmsEnergy(quieter.at("answer").data(), quieter.at("answer").size()) / cfg.tts_rms);
  EXPECT_NEAR(db2, -12, 0.5);
}

// ── Loopback TCP helper for Ollama & Wyoming client tests ─────────────────────

namespace {

struct OneShotServer {
  int listen_fd = -1;
  int port = 0;
  std::thread t;

  explicit OneShotServer(std::function<void(int)> handler) {
    listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;  // ephemeral port
    EXPECT_EQ(bind(listen_fd, reinterpret_cast<sockaddr*>(&a), sizeof a), 0);
    EXPECT_EQ(listen(listen_fd, 4), 0);
    socklen_t len = sizeof a;
    getsockname(listen_fd, reinterpret_cast<sockaddr*>(&a), &len);
    port = ntohs(a.sin_port);
    t = std::thread([this, h = std::move(handler)] {
      int c = accept(listen_fd, nullptr, nullptr);
      if (c >= 0) {
        h(c);
        close(c);
      }
    });
  }

  ~OneShotServer() {
    shutdown(listen_fd, SHUT_RDWR);
    close(listen_fd);
    if (t.joinable()) t.join();
  }
};

void DrainHttpRequest(int fd) {
  std::string req;
  char buf[1024];
  size_t header_end = std::string::npos, content_len = 0;
  while (true) {
    ssize_t n = recv(fd, buf, sizeof buf, 0);
    if (n <= 0) break;
    req.append(buf, size_t(n));
    if (header_end == std::string::npos) {
      header_end = req.find("\r\n\r\n");
      if (header_end != std::string::npos) {
        std::smatch m;
        std::regex re("Content-Length:\\s*(\\d+)", std::regex::icase);
        std::string hdrs = req.substr(0, header_end);
        if (std::regex_search(hdrs, m, re)) content_len = std::stoul(m[1]);
      }
    }
    if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
  }
}

void SendAll(int fd, const std::string& s) {
  send(fd, s.data(), s.size(), MSG_NOSIGNAL);
}

}  // namespace

// ── OllamaClient ──────────────────────────────────────────────────────────────

TEST(OllamaClient, HandlesNullJsonFieldsAndToolCall) {
  OneShotServer srv([](int c) {
    DrainHttpRequest(c);
    std::string body =
        R"({"message":{"role":"assistant","content":null,"tool_calls":null}})" "\n"
        R"({"message":{"role":"assistant","content":"Hello there. ","tool_calls":[{"function":{"name":"transfer_call","arguments":{"department":"sales"}}}]}})" "\n"
        R"({"message":{"role":"assistant","content":null},"done":true})" "\n";
    SendAll(c, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n" + body);
  });

  Config cfg;
  cfg.ollama = "http://127.0.0.1:" + std::to_string(srv.port);
  cfg.directory = {{"sales", "1042"}};
  std::vector<std::string> said;
  auto r = MakeOllamaClient(cfg)->Chat({{{"role", "user"}, {"content", "hi"}}},
                                       [&](const std::string& s) { said.push_back(s); return true; });
  EXPECT_EQ(r.status, 200);
  EXPECT_EQ(r.transfer, "sales");
  EXPECT_EQ(said, std::vector<std::string>{"Hello there."});
}

TEST(OllamaClient, DoesNotSpeakNon200ErrorBody) {
  OneShotServer srv([](int c) {
    DrainHttpRequest(c);
    std::string body = "model not found";
    SendAll(c, "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n" + body);
  });

  Config cfg;
  cfg.ollama = "http://127.0.0.1:" + std::to_string(srv.port);
  std::vector<std::string> said;
  auto r = MakeOllamaClient(cfg)->Chat({{{"role", "user"}, {"content", "hi"}}},
                                       [&](const std::string& s) { said.push_back(s); return true; });
  EXPECT_EQ(r.status, 404);
  EXPECT_TRUE(said.empty());
}

// ── Wyoming clients ───────────────────────────────────────────────────────────

TEST(Wyoming, RejectsAddressWithoutPort) {
  Config cfg;
  cfg.whisper = "no-port-here";
  cfg.piper = "no-port-here";
  EXPECT_TRUE(MakeWyomingAsrClient(cfg)->Transcribe({1, 2, 3}).empty());
  EXPECT_TRUE(MakeWyomingTtsClient(cfg)->Synthesize("hi").empty());
}

TEST(Wyoming, RejectsNegativeLengthHeaderSafely) {
  OneShotServer srv([](int c) {
    char buf[256];
    recv(c, buf, sizeof buf, 0);
    SendAll(c, R"({"type":"audio-chunk","payload_length":-5})" "\n");
  });

  Config cfg;
  cfg.piper = "127.0.0.1:" + std::to_string(srv.port);
  EXPECT_TRUE(MakeWyomingTtsClient(cfg)->Synthesize("hi").empty());
}

TEST(Wyoming, HandlesOddLengthAudioPayloadSafely) {
  OneShotServer srv([](int c) {
    char buf[256];
    recv(c, buf, sizeof buf, 0);
    // 5 bytes = 2 valid int16_t samples + 1 trailing byte
    std::string payload = {1, 0, 2, 0, 99};
    SendAll(c, R"({"type":"audio-start","data":{"rate":16000}})" "\n" +
                   std::string(R"({"type":"audio-chunk","payload_length":5})" "\n") + payload +
                   R"({"type":"audio-stop"})" "\n");
  });

  Config cfg;
  cfg.piper = "127.0.0.1:" + std::to_string(srv.port);
  auto pcm = MakeWyomingTtsClient(cfg)->Synthesize("hi");
  EXPECT_EQ(pcm, (std::vector<int16_t>{1, 2}));
}
