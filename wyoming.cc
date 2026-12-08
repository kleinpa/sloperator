// wyoming.cc — Wyoming protocol (newline JSON header + data + payload over TCP) ASR/TTS clients.

#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>

#include "absl/log/log.h"
#include "clients.h"

using json = nlohmann::json;

namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 64 * 1024 * 1024;

// Splits "host:port" or "[ipv6]:port". Returns false if no port is present.
bool SplitHostPort(const std::string& addr, std::string& host, std::string& port) {
  if (addr.empty()) return false;
  if (addr.front() == '[') {
    auto close = addr.find(']');
    if (close == std::string::npos || close + 2 > addr.size() || addr[close + 1] != ':') return false;
    host = addr.substr(1, close - 1);
    port = addr.substr(close + 2);
  } else {
    auto c = addr.rfind(':');
    if (c == std::string::npos || c == 0 || c + 1 >= addr.size()) return false;
    host = addr.substr(0, c);
    port = addr.substr(c + 1);
  }
  return !host.empty() && !port.empty();
}

int Connect(const std::string& addr, int timeout_s) {
  std::string host, port;
  if (!SplitHostPort(addr, host, port)) {
    LOG(ERROR) << "[wyoming] invalid host:port: " << addr;
    return -1;
  }
  addrinfo hints{}, *res = nullptr;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0) {
    LOG(ERROR) << "[wyoming] resolve failed: " << addr;
    return -1;
  }
  int fd = -1;
  for (auto* p = res; p && fd < 0; p = p->ai_next) {
    fd = socket(p->ai_family, p->ai_socktype, 0);
    if (fd >= 0 && connect(fd, p->ai_addr, p->ai_addrlen) != 0) {
      close(fd);
      fd = -1;
    }
  }
  freeaddrinfo(res);
  if (fd >= 0) {
    timeval tv{timeout_s, 0};  // a hung service must not hang the call
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  } else {
    LOG(ERROR) << "[wyoming] connect failed: " << addr;
  }
  return fd;
}

bool IO(int fd, void* p, size_t n, bool tx) {
  for (auto* b = static_cast<char*>(p); n;) {
    ssize_t r = tx ? send(fd, b, n, MSG_NOSIGNAL) : recv(fd, b, n, 0);
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

bool Send(int fd, const std::string& type, const json& data = {},
          const void* payload = nullptr, size_t len = 0) {
  std::string d = data.is_null() ? "" : data.dump();
  json h = {{"type", type}, {"version", "1.8.0"}};
  if (!d.empty()) h["data_length"] = d.size();
  if (len) h["payload_length"] = len;
  std::string hs = h.dump() + "\n";
  return IO(fd, hs.data(), hs.size(), true) && IO(fd, d.data(), d.size(), true) &&
         (!len || IO(fd, const_cast<void*>(payload), len, true));
}

bool ReadLength(const json& j, const char* key, size_t& out) {
  auto it = j.find(key);
  if (it == j.end() || it->is_null()) {
    out = 0;
    return true;
  }
  if (!it->is_number_integer()) return false;
  int64_t v = it->get<int64_t>();
  if (v < 0 || uint64_t(v) > kMaxBodyBytes) return false;
  out = size_t(v);
  return true;
}

struct Msg {
  std::string type;
  json data;
  std::string payload;
};

Msg Recv(int fd) {
  std::string h;
  for (char c; recv(fd, &c, 1, 0) == 1 && c != '\n';) {
    if (h.size() >= kMaxHeaderBytes) return {};
    h += c;
  }
  json j = json::parse(h, nullptr, false);
  if (!j.is_object()) return {};

  size_t data_len = 0, payload_len = 0;
  if (!ReadLength(j, "data_length", data_len) || !ReadLength(j, "payload_length", payload_len))
    return {};

  std::string d(data_len, 0);
  Msg m{j.contains("type") && j["type"].is_string() ? j["type"].get<std::string>() : "",
        {},
        std::string(payload_len, 0)};
  if (!IO(fd, d.data(), d.size(), false) || !IO(fd, m.payload.data(), m.payload.size(), false))
    return {};
  if (!d.empty()) m.data = json::parse(d, nullptr, false);
  if (j.contains("data") && j["data"].is_object()) m.data = j["data"];  // inline data (older servers)
  return m;
}

struct WyomingAsr : AsrClient {
  std::string addr, language;
  int timeout_s;
  explicit WyomingAsr(const Config& cfg)
      : addr(cfg.whisper), language(cfg.language), timeout_s(cfg.service_timeout_s) {}

  std::string Transcribe(const std::vector<int16_t>& pcm) override {
    int fd = Connect(addr, timeout_s);
    if (fd < 0) return {};
    json fmt = {{"rate", kAudioRate}, {"width", 2}, {"channels", 1}};
    std::string text;
    if (Send(fd, "transcribe", {{"language", language}}) && Send(fd, "audio-start", fmt) &&
        Send(fd, "audio-chunk", fmt, pcm.data(), pcm.size() * sizeof(int16_t)) &&
        Send(fd, "audio-stop")) {
      for (Msg m; !(m = Recv(fd)).type.empty();) {
        if (m.type == "transcript") {
          if (m.data.is_object() && m.data.contains("text") && m.data["text"].is_string())
            text = m.data["text"].get<std::string>();
          break;
        } else if (m.type == "error") {
          LOG(ERROR) << "[stt] " << m.data;
          break;
        }
      }
    }
    close(fd);
    return text;
  }
};

struct WyomingTts : TtsClient {
  std::string addr;
  int timeout_s;
  explicit WyomingTts(const Config& cfg) : addr(cfg.piper), timeout_s(cfg.service_timeout_s) {}

  std::vector<int16_t> Synthesize(const std::string& text) override {
    int fd = Connect(addr, timeout_s);
    if (fd < 0) return {};
    std::vector<int16_t> pcm;
    int rate = kAudioRate;
    if (Send(fd, "synthesize", {{"text", text}})) {
      for (Msg m; !(m = Recv(fd)).type.empty() && m.type != "audio-stop";) {
        if (m.type == "audio-start") {
          if (m.data.is_object() && m.data.contains("rate") && m.data["rate"].is_number_integer())
            rate = m.data["rate"].get<int>();
        } else if (m.type == "audio-chunk") {
          size_t samples = m.payload.size() / sizeof(int16_t);
          if (samples > 0) {
            size_t old_size = pcm.size();
            pcm.resize(old_size + samples);
            std::memcpy(pcm.data() + old_size, m.payload.data(), samples * sizeof(int16_t));
          }
        } else if (m.type == "error") {
          LOG(ERROR) << "[tts] " << m.data;
          break;
        }
      }
    }
    close(fd);
    return Resample(pcm, rate, kAudioRate);
  }
};

}  // namespace

std::unique_ptr<AsrClient> MakeWyomingAsrClient(const Config& cfg) {
  return std::make_unique<WyomingAsr>(cfg);
}

std::unique_ptr<TtsClient> MakeWyomingTtsClient(const Config& cfg) {
  return std::make_unique<WyomingTts>(cfg);
}
