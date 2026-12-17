// sip.cc — PJSIP audio port, call lifecycle, and account glue.

#include "sip.h"

#include "absl/log/log.h"

BotAudioPort::BotAudioPort(Session& s) : s_(s) {
  pj::MediaFormatAudio f;
  f.type = PJMEDIA_TYPE_AUDIO;
  f.clockRate = kAudioRate;
  f.channelCount = 1;
  f.bitsPerSample = 16;
  f.frameTimeUsec = kFrameMs * 1000;
  createPort("bot", f);
}

void BotAudioPort::onFrameRequested(pj::MediaFrame& f) {
  f.type = PJMEDIA_FRAME_TYPE_AUDIO;
  f.buf.resize(f.size);
  s_.audio_out.Pop(reinterpret_cast<int16_t*>(f.buf.data()), f.size / 2);
}

void BotAudioPort::onFrameReceived(pj::MediaFrame& f) {
  if (f.type == PJMEDIA_FRAME_TYPE_AUDIO)
    s_.ProcessRxFrame(reinterpret_cast<const int16_t*>(f.buf.data()), int(f.size / 2));
}

BotCall::BotCall(BotAccount& a, int id) : pj::Call(a, id), acc_(a) { live++; }
BotCall::~BotCall() { live--; }

void BotCall::onCallState(pj::OnCallStateParam&) {
  auto ci = getInfo();
  LOG(INFO) << ci.remoteUri << " [call] " << ci.stateText;
  if (ci.state != PJSIP_INV_STATE_DISCONNECTED) return;
  port_.reset();
  if (session_) {
    session_->Stop();
    acc_.RetireSession(std::move(session_));
  }
  delete this;
}

// Our leg is done once the REFER resolves either way; otherwise it holds a
// call slot (max_calls) until the caller hangs up.
void BotCall::onCallTransferStatus(pj::OnCallTransferStatusParam& p) {
  LOG(INFO) << getInfo().remoteUri << " [call] transfer " << p.statusCode << " " << p.reason;
  if (!p.finalNotify) return;
  p.cont = false;
  pj::CallOpParam op;
  try {
    hangup(op);
  } catch (pj::Error& e) {
    LOG(ERROR) << "[call] hangup: " << e.info();
  }
}

void BotCall::onCallMediaState(pj::OnCallMediaStateParam&) {
  auto ci = getInfo();
  const Config& cfg = acc_.cfg();
  for (unsigned i = 0; i < ci.media.size(); i++) {
    if (ci.media[i].type != PJMEDIA_TYPE_AUDIO) continue;
    auto* aud = ci.media[i].status == PJSUA_CALL_MEDIA_ACTIVE
                    ? dynamic_cast<pj::AudioMedia*>(getMedia(i))
                    : nullptr;
    if (!aud) continue;
    if (!session_) {
      std::string pbx = cfg.pbx;
      auto xfer = [cid = getId(), pbx](const std::string& ext) {
        static thread_local pj_thread_desc desc;
        static thread_local pj_thread_t* thr;
        if (!thr) pj_thread_register("xfer", desc, &thr);
        std::string uri = "sip:" + ext + (pbx.empty() ? "" : "@" + pbx);
        pj_str_t to = pj_str(uri.data());
        if (pj_status_t st = pjsua_call_xfer(cid, &to, nullptr); st != PJ_SUCCESS) {
          char e[80];
          LOG(ERROR) << "[call] transfer failed: " << pj_strerror(st, e, sizeof e).ptr;
        }
      };
      session_ = std::make_unique<Session>(cfg, acc_.greeting_pcm(), ci.remoteUri, xfer,
                                           MakeAsr(cfg), MakeTts(cfg), MakeOllamaClient(cfg));
      session_->Start();
      port_ = std::make_unique<BotAudioPort>(*session_);
    }
    try {
      aud->startTransmit(*port_);
      port_->startTransmit(*aud);
      LOG(INFO) << ci.remoteUri << " [media] RTP connected";
    } catch (pj::Error& e) {
      LOG(ERROR) << "[media] " << e.info();
    }
  }
}

void BotAccount::RetireSession(std::unique_ptr<Session> s) {
  std::vector<std::thread> finished;
  auto done = std::make_shared<std::atomic_bool>(false);
  {
    std::lock_guard l(cleanup_mu_);
    for (auto it = cleanup_threads_.begin(); it != cleanup_threads_.end();) {
      if (it->done->load()) {
        finished.push_back(std::move(it->thread));
        it = cleanup_threads_.erase(it);
      } else {
        ++it;
      }
    }
    cleanup_threads_.push_back({done, std::thread([sess = std::move(s), done]() mutable {
                                  sess.reset();
                                  done->store(true);
                                })});
  }
  for (auto& t : finished) {
    if (t.joinable()) t.join();
  }
}

void BotAccount::DrainCleanup() {
  std::vector<CleanupEntry> entries;
  {
    std::lock_guard l(cleanup_mu_);
    entries.swap(cleanup_threads_);
  }
  for (auto& e : entries) {
    if (e.thread.joinable()) e.thread.join();
  }
}

namespace {

// Runs on a PJSIP worker. Matches the SIP Call-ID because pjsua reuses call slots.
struct CallDeadline {
  int id;
  std::string sip_id;
  int max_call_s;
};

void HangupAtDeadline(void* p) {
  std::unique_ptr<CallDeadline> d(static_cast<CallDeadline*>(p));
  pjsua_call_info i;
  if (pjsua_call_get_info(d->id, &i) != PJ_SUCCESS || pj_strcmp2(&i.call_id, d->sip_id.c_str()))
    return;
  LOG(WARNING) << std::string(i.remote_info.ptr, i.remote_info.slen)
               << " [call] hanging up: max_call_s=" << d->max_call_s;
  pjsua_call_hangup(d->id, 0, nullptr, nullptr);
}

}  // namespace

void BotAccount::onIncomingCall(pj::OnIncomingCallParam& prm) {
  LOG(INFO) << "[call] incoming from " << prm.rdata.srcAddress;
  auto* c = new BotCall(*this, prm.callId);
  pj::CallOpParam op;
  try {
    if (BotCall::live > cfg_.max_calls) {
      LOG(WARNING) << c->getInfo().remoteUri << " [call] busy: " << cfg_.max_calls
                   << " calls up (max_calls); 486";
      op.statusCode = PJSIP_SC_BUSY_HERE;
      c->hangup(op);
      return;
    }
    std::string sip_id = c->getInfo().callIdString;
    op.statusCode = PJSIP_SC_OK;
    c->answer(op);
    if (cfg_.max_call_s > 0) {
      auto* d = new CallDeadline{prm.callId, std::move(sip_id), cfg_.max_call_s};
      if (pjsua_schedule_timer2(HangupAtDeadline, d, unsigned(cfg_.max_call_s) * 1000u) != PJ_SUCCESS) {
        LOG(ERROR) << "[call] failed to schedule max_call_s timer";
        delete d;
      }
    }
  } catch (pj::Error& e) {
    LOG(ERROR) << "[call] answer/hangup failed: " << e.info();
    delete c;
  }
}
