#pragma once
// sip.h — PJSIP audio port, call lifecycle, and account glue.

#include <pjsua2.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "config.h"
#include "session.h"

class BotAudioPort : public pj::AudioMediaPort {
 public:
  explicit BotAudioPort(Session& s);
  void onFrameRequested(pj::MediaFrame& f) override;
  void onFrameReceived(pj::MediaFrame& f) override;

 private:
  Session& s_;
};

class BotAccount;

class BotCall : public pj::Call {
 public:
  BotCall(BotAccount& a, int id);
  ~BotCall() override;
  static inline std::atomic_int live{0};  // incl. ones being rejected

  void onCallState(pj::OnCallStateParam&) override;
  void onCallMediaState(pj::OnCallMediaStateParam&) override;
  void onCallTransferStatus(pj::OnCallTransferStatusParam&) override;

 private:
  BotAccount& acc_;
  std::unique_ptr<Session> session_;
  std::unique_ptr<BotAudioPort> port_;
};

class BotAccount : public pj::Account {
 public:
  BotAccount(const Config& cfg, const std::vector<int16_t>& greeting_pcm)
      : cfg_(cfg), greeting_pcm_(greeting_pcm) {}
  ~BotAccount() override { DrainCleanup(); }

  void onIncomingCall(pj::OnIncomingCallParam& prm) override;

  const Config& cfg() const { return cfg_; }
  const std::vector<int16_t>& greeting_pcm() const { return greeting_pcm_; }

  // Moves a finished Session off the PJSIP thread to join safely, and joins all
  // cleanup threads before shutdown.
  void RetireSession(std::unique_ptr<Session> s);
  void DrainCleanup();

 private:
  struct CleanupEntry {
    std::shared_ptr<std::atomic_bool> done;
    std::thread thread;
  };
  const Config& cfg_;
  const std::vector<int16_t>& greeting_pcm_;
  std::mutex cleanup_mu_;
  std::vector<CleanupEntry> cleanup_threads_;
};
