// test_chatbot.cc — unit tests for chatbot_lib.h.

#include "chatbot_lib.h"

#include <gtest/gtest.h>

static std::vector<int16_t> Sine(int n, int rate, double hz, double amp = 8000) {
  std::vector<int16_t> v(n);
  for (int i = 0; i < n; i++) v[i] = int16_t(amp * std::sin(2 * M_PI * hz * i / rate));
  return v;
}
static int ZeroCrossings(const std::vector<int16_t>& v) {
  int z = 0;
  for (size_t i = 1; i < v.size(); i++) z += (v[i - 1] < 0) != (v[i] < 0);
  return z;
}

// Regression: 22050→16000 used to step by int(1.378)=1, i.e. no decimation —
// playback ran at 73% speed, ~5 semitones low.
TEST(Resample, KeepsPitchAndDuration) {
  auto in = Sine(22050, 22050, 440);  // 1 s
  auto out = Resample(in, 22050, 16000);
  EXPECT_EQ(out.size(), 16000u);
  EXPECT_NEAR(ZeroCrossings(out), 880, 4);
}

TEST(Resample, RemovesAliasesWhenDownsampling) {
  // 10 kHz is above the 8 kHz output Nyquist: should be filtered, not folded.
  auto out = Resample(Sine(24000, 24000, 10000), 24000, 16000);
  EXPECT_LT(RmsEnergy(out.data() + 100, out.size() - 200), 8000 / std::sqrt(2) * 0.05);
}

TEST(Resample, UnityGainAndPassthrough) {
  auto out = Resample(std::vector<int16_t>(2205, 1000), 22050, 16000);
  for (size_t i = 0; i < out.size(); i++) ASSERT_EQ(out[i], 1000) << i;
  auto same = Sine(100, 16000, 440);
  EXPECT_EQ(Resample(same, 16000, 16000), same);
  EXPECT_EQ(Resample(same, 0, 16000), same);
  EXPECT_EQ(Resample(same, 16000, -1), same);
}

TEST(Varispeed, OldBugVoiceIsSlowerAndDeeper) {
  auto in = Sine(16000, 16000, 440);  // 1 s
  auto out = Varispeed(in, 16000.0 / 22050);
  EXPECT_NEAR(out.size(), 22050u, 2);       // 38% longer
  EXPECT_NEAR(ZeroCrossings(out), 880, 4);  // same cycles, longer time: 440 → ~319 Hz
  EXPECT_EQ(Varispeed(in, 1), in);
  EXPECT_EQ(Varispeed(in, 0), in);
  EXPECT_EQ(Varispeed(in, -0.5), in);
}

TEST(Normalize, HitsTargetRmsWithPeakCap) {
  auto quiet = Sine(16000, 16000, 300, 500);
  Normalize(quiet, 4000);
  EXPECT_NEAR(RmsEnergy(quiet.data(), quiet.size()), 4000, 20);

  std::vector<int16_t> spiky(1000, 10);
  spiky[500] = 1000;  // crest factor too high for the RMS target
  Normalize(spiky, 4000);
  EXPECT_LE(*std::max_element(spiky.begin(), spiky.end()), 29000);

  std::vector<int16_t> silence(100, 0);
  Normalize(silence, 4000);
  EXPECT_EQ(silence, std::vector<int16_t>(100, 0));
}

TEST(SplitSentences, StreamsCompleteSentencesOnly) {
  std::string buf;
  std::vector<std::string> got;
  for (const char* tok : {"Hi", " there", ". It", " costs", " 3", ".", "5 dollars", "! Bye"})
    for (auto& s : SplitSentences(buf += tok)) got.push_back(s);
  EXPECT_EQ(got, (std::vector<std::string>{"Hi there.", "It costs 3.5 dollars!"}));
  EXPECT_EQ(buf, " Bye");
}

TEST(SplitSentences, SoftBreakOnlyForLongClauses) {
  std::string a = "Sure, one moment";
  EXPECT_TRUE(SplitSentences(a, 4).empty());  // "Sure," is too short to send alone
  std::string b = "Sure thing, let me check that, okay";
  EXPECT_EQ(SplitSentences(b, 4), std::vector<std::string>{"Sure thing, let me check that,"});
  // Default: whole sentences only (natural prosody), even for long lists.
  std::string c = "The departments are: Clock, GE Rotary Phone, Oxygen, and Polycom";
  EXPECT_TRUE(SplitSentences(c).empty());
}

// Regression: only the first clause could break early, so a long list after it
// waited for the whole sentence to be generated — seconds of silence on CPU.
TEST(SplitSentences, LongListsKeepStreaming) {
  std::string buf = "The departments are: Clock, GE Rotary Phone, Oxygen, PHONE-MATE, Peter, Pixel 7, "
                    "Pixel 9, Polycom, USRobotics, and Western Electric 500. Anything";
  EXPECT_EQ(SplitSentences(buf, 4, 8),
            (std::vector<std::string>{"The departments are: Clock,",
                                      "GE Rotary Phone, Oxygen, PHONE-MATE, Peter, Pixel 7,",
                                      "Pixel 9, Polycom, USRobotics, and Western Electric 500."}));
}

TEST(CleanSentence, TrimsAndRejectsJunk) {
  EXPECT_EQ(CleanSentence("  \"**Hello.**\"\n"), "Hello.");
  EXPECT_EQ(CleanSentence(" . "), "");
  EXPECT_EQ(CleanSentence("\"A\""), "");
}

TEST(Vad, DetectsUtteranceAndDropsBlips) {
  Vad v;
  v.p.threshold = 500;
  v.p.silence_ms = 100;
  v.p.min_speech_ms = 100;  // 5 silent frames end it; >= 5 voiced frames needed
  auto loud = Sine(kFrameSamples, kAudioRate, 440), quiet = std::vector<int16_t>(kFrameSamples);
  auto feed = [&](auto& f, int n) {
    bool done = false;
    for (int i = 0; i < n; i++) done |= v.ProcessFrame(f.data(), f.size());
    return done;
  };
  EXPECT_FALSE(feed(quiet, 20));            // silence alone does nothing
  EXPECT_FALSE(feed(loud, 2) || feed(quiet, 10));  // too short: dropped
  EXPECT_FALSE(feed(loud, 6));
  EXPECT_TRUE(feed(quiet, 5));
  EXPECT_EQ(v.ready.size(), size_t(11 * kFrameSamples));  // speech + trailing silence
}

TEST(Vad, CapsContinuousSpeechAtMaxSpeechS) {
  Vad v;
  v.p.threshold = 500;
  v.p.silence_ms = 600;
  v.p.min_speech_ms = 100;
  v.p.max_speech_s = 0.2;  // 10 frames
  auto loud = Sine(kFrameSamples, kAudioRate, 440);
  bool done = false;
  for (int i = 0; i < 10; i++) done |= v.ProcessFrame(loud.data(), loud.size());
  EXPECT_TRUE(done);
  EXPECT_EQ(v.ready.size(), size_t(10 * kFrameSamples));
}

TEST(AudioQueue, FillerPlaysOnlyInGaps) {
  AudioQueue q;
  q.SetFiller({7, 8});
  EXPECT_TRUE(q.Busy());
  q.Push({1, 2, 3});
  int16_t out[6];
  q.Pop(out, 6);  // real audio first, then the loop from its start
  EXPECT_EQ(std::vector<int16_t>(out, out + 6), (std::vector<int16_t>{1, 2, 3, 7, 8, 7}));
  q.SetFiller({});
  q.Pop(out, 2);
  EXPECT_EQ(out[0], 0);
  EXPECT_FALSE(q.Busy());
}

TEST(AudioQueue, PopsInOrderAndPadsWithSilence) {
  AudioQueue q;
  q.Push({1, 2, 3});
  int16_t out[5];
  q.Pop(out, 2);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 2);
  q.Pop(out, 5);
  EXPECT_EQ(std::vector<int16_t>(out, out + 5), (std::vector<int16_t>{3, 0, 0, 0, 0}));
  EXPECT_EQ(q.Size(), 0u);
}
