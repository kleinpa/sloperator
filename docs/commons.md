# The Commons Operator

*Design doc, draft. Goals come from a conversation between Ian, Peter and hef on
2026-12-16. The design is a proposal.*

Pretrain a ~100M-parameter causal LM from scratch on public-domain text, serve it
CPU-only on an old desktop, and have it answer the phone.

[Sloperator](../README.md) already handles the phone: SIP, VAD, speech recognition
(ASR), speech synthesis (TTS) and call transfer, with Qwen3 4B as the LLM. This
project replaces that LLM with a model about 1/40th the size whose full training set
we can list, and moves call routing out of the LLM into a dedicated classifier.

## Requirements

- **Provenance.** Pretraining, fine-tuning and evaluation data are public domain or
  written by us. No web crawls, no synthetic data from models trained on them, no
  distillation, no fine-tuning of third-party checkpoints.
- **Inference budget.** 6-core, 35 W desktop CPU from 2018, no GPU. Training may use one.
- **Human in the loop.** The operator exists to connect callers to people. We write
  the instruction data and run the listening tests ourselves.
- **Alignment.** The operator respects the rights and values of the commons, and will
  say so.

**Non-goals:** knowledge of events after 1930.

## Target behaviour

Hand-written reference dialogues:

> **Operator:** Good afternoon. You have reached the exchange, which belongs to
> everyone. How may I direct your call?
>
> **Caller:** Hi, I'd like to buy a couple of these for my office.
>
> **Operator:** You wish to make a purchase. We do not hold it against you.
> Connecting you to sales now.

> **Caller:** What time do you close?
>
> **Operator:** We are open nine to five, Monday to Friday. The eight-hour day was
> won at some cost, and we observe it.

## Architecture

```
                           ┌ p ≥ 0.8 ───→ LM: one line → transfer
audio → VAD → ASR → router ┼ 0.4–0.8 ───→ "Did you want sales?"
                           └ p < 0.4 ───→ LM reply → TTS, next turn
```

Routing is gated ahead of generation, and the LM has no transfer tool. A caller who
asks for sales gets sales, whatever the LM is generating about enclosure at the time.
Where the two compete for effort, routing accuracy wins.

### Router

- **Model:** cross-encoder. Input is the recent dialogue plus one department
  description; output is a single logit, scored once per department. New departments
  are a config change, with no retraining.
- **Initialisation:** our pretrained LM with a linear head on the last token,
  fine-tuned with binary cross-entropy. Include hard negatives: callers who mention a
  department without wanting it.
- **Calibration:** temperature scaling on a dev split. The thresholds above are
  starting points, tuned on dev and never on test.
- **Baseline:** [Laya](https://laya-ai.com/), an off-the-shelf decision model of
  322M to 421M parameters. It descends from ModernBERT and Qwen, so it fails the
  provenance requirement. We use it as a placeholder and baseline, never as a teacher.

### Language model

| | Proposal | Rationale |
|---|---|---|
| Architecture | Llama-style decoder: RoPE, RMSNorm, SwiGLU, tied embeddings | Supported by llama.cpp and Ollama without custom ops |
| Shape | 24 layers, d_model 576, 9 heads, FFN 1,536 | 100.3M parameters |
| Tokenizer | SentencePiece, 8,192 vocab, trained on our corpus | Embeddings are only 4.7M parameters; no borrowed vocabulary |
| Context | 2,048 tokens | System prompt plus 8 turns of history |
| Quantisation | Q8_0 GGUF, ~105 MB | Little to gain from going lower at this size |
| Sampling | Temperature 0.9, top-p 0.95 to start | Low temperatures push small models into repetition loops |

**Best-of-n decoding (the committee).** TTS consumes roughly 4 tokens/s. CPU decoding
is mostly memory-bandwidth bound, so a ~100 MB model should run far faster than that.
We spend the headroom sampling *n* candidates in a batch and reranking them for
brevity and character. The operator then reads out the resolution. Reranking needs
complete candidates, so it trades away streaming. Keep *n* and the reply length small
enough to stay within the latency target.

## Data

### Pretraining: ~10B tokens of pre-1931 English

Works published before 1931 are in the US public domain. The main source is
[Common Corpus](https://arxiv.org/abs/2506.01732) (~2T tokens, with a large collection
of public-domain books and newspapers).

Pipeline:

1. **Filter** by language, date and licence metadata.
2. **Quality-filter OCR** using dictionary-word ratio and n-gram perplexity. Prefer
   books to newspapers, which scan badly.
3. **Deduplicate** with MinHash. Popular books appear in many editions.
4. **Check for temporal leakage.** Reprints carry modern introductions, and dates are
   often wrong. Search for anachronisms and drop the offending documents.
5. **Screen for harm.** Text of this age carries the prejudices of its time, and this
   model talks to whoever calls.
6. **Tokenise** to `uint16` shards, about 20 GB in total.

The knowledge cutoff is therefore 1930. The model will not have heard of email or
voicemail, and will be strong on telegrams, rail timetables and the price of coal.
Present-day facts come from `knowledge`, in context.

### Fine-tuning

| Stage | Source | Purpose |
|---|---|---|
| Continued pretraining | Morris, Kropotkin, Debs, Winstanley, the 1888 English *Manifesto*, co-operative society pamphlets | Politics |
| Continued pretraining | Telephone operating manuals, etiquette guides | Register and call handling |
| SFT | Plays (Shaw and others), parsed into two-speaker turns | Turn-taking |
| SFT | A few hundred calls written by us | The task itself |

SFT masks the loss on caller turns. Plays go first and our own calls last, since the
final stage has the most influence on style.

### Provenance ledger

One row per source: title, author, translator, date, origin, and *why* it is public
domain. Every document carries its ledger ID through to the shards, so we can drop a
category and retrain. This takes up Ian's point that some works got there by state
intervention or by the author's death. Translations are recorded separately, since an
old book can have a translation still in copyright.

## Training

| | Plan |
|---|---|
| Budget | 10B tokens, about 20k steps at ~0.5M tokens per step |
| Optimiser | AdamW, warmup then cosine decay, gradient clipping at 1.0 |
| Precision | bf16 autocast, `torch.compile`, fused attention kernels |
| Memory | Micro-batches with gradient accumulation to fit 10–12 GB |
| Checkpoints | Hourly, with optimiser and dataloader state, so runs can be pre-empted when someone wants their computer back |

**Compute.** A published run trained a [124M model on 10B tokens in 20 hours on one
RTX 4090](https://huggingface.co/rhysjones/gpt2-124M-edu-fineweb-10B). We have an RTX
3080 and an RTX 5070, each with a bit over a third of a 4090's raw throughput.
Estimate: **two to three days** on either, to be replaced by measured tokens/s from
the pilot run.

No distributed training: the cards are in separate machines, and gradient sync over
home internet would dominate step time. One card pretrains while the other runs
ablations, fine-tuning and the router.

**Prior work**

- [TimeCapsuleLLM](https://huggingface.co/collections/haykgrigorian/timecapsulellm-1800-1875-london):
  trained from scratch on London texts from 1800 to 1875. Closest to our data approach.
- [Monad](https://huggingface.co/PleIAs/Monad): 56M parameters with a vocabulary under
  8k. Evidence that this scale can work, though trained on synthetic data.

We haven't found one that answers the phone.

## Evaluation

| Component | Metric | Target |
|---|---|---|
| Router | Accuracy on clear requests | ≥ 95% |
| Router | False transfer rate | < 2% |
| Router | Calibration (ECE), precision/recall by threshold | Reported |
| LM | Held-out loss in bits per byte, comparable across tokenizers | Reported |
| LM | Repetition rate, anachronism rate | Reported |
| System | End of caller speech to first audio, p95, on target CPU | < 2 s |
| System | Listening test: each of us calls it | We stay on the line longer than we needed to |

**Routing eval set:** 400 utterances written by us, half of which should transfer and
half not, covering clear, vague, rude and out-of-scope calls. We synthesise them with
several TTS voices, add noise, and transcribe them with the production ASR, so the
router is scored on realistic recognition errors. Split into dev and test by
utterance, never by voice. At this size the results separate good from bad, not 95%
from 97%. Add real recordings of us as we collect them.

**Baselines:** Laya, and Qwen3 4B with tool calling (the current system).

## Tooling

Training lives in a separate Python repo. Sloperator stays C++ and Bazel. The
interface between them is a model artifact: GGUF for the LM, ONNX for everything else.

| Job | Tool |
|---|---|
| Environment | `uv` with a lockfile; WSL2 on Windows |
| Training | PyTorch, one nanoGPT-style script, Hugging Face Llama format for export |
| Data | `datasets` (streaming), Parquet, then memory-mapped shards |
| Ledger | CSV in git, so disputes about a source happen in pull requests |
| Tracking | TensorBoard; every run logs its git commit, config and data version |
| Artifacts | Private Hugging Face repo |

**Serving**

- **LM:** `convert_hf_to_gguf.py` → Q8_0 → Ollama, then change `model` in the config.
- **Router:** ONNX, in-process, as the speech models already are. Ollama isn't a
  natural fit for a custom classification head.

**Risks**

- *Export:* custom tokenizers often break GGUF conversion. Test the whole path with
  random weights before spending GPU-days.
- *Drivers:* the 5070 needs a PyTorch build for CUDA 12.8 or later, which should also
  work on the 3080.
- *Disk:* filtering Common Corpus needs a few hundred GB of scratch space.

## Integration with Sloperator

- Add a `RouterClient` interface and factory to `clients.h`, called in `Session::Run`
  between `Transcribe` and `Chat`. The existing transfer path can be reused.
- Add department descriptions to the config. `directory` holds only name → extension.
- With the router on, stop sending the `transfer_call` tool and leave `transfer_intro`
  out of the system prompt. Both are tied to `directory` today, and our LM won't
  support tools.
- Always play `transfer_say`. It is currently skipped if the LM has already spoken,
  and ours may have been speaking about something else.
- Put transcript logging behind a flag. Caller speech is currently logged verbatim.
  With respect to hef's proposal, the operator will not be name-dropping callers'
  private details.

## Milestones

1. **Router interface, with Laya behind it.** *Exit:* a call transfers without the LM.
2. **Routing eval set.** *Exit:* scores for both baselines.
3. **Pilot run.** Export random weights end to end, then pretrain a 10M model on a few
   hundred books. Expect gibberish, then fragments. *Exit:* both have answered a call,
   and we have measured tokens/s for training and inference.
4. **Corpus v1 and ledger.** *Exit:* Ian would defend every category in it.
5. **100M pretraining, then SFT and router fine-tuning.** *Exit:* the router meets its
   targets and our models replace the placeholders.
6. **Best-of-n.** Sweep n = 1, 3, 5 on the target CPU. *Exit:* n chosen by ear, within
   the latency target.

## Later: speech

Same provenance rule, with one addition: **voice data needs the speaker's consent.**
A public-domain licence makes a recording legal to use, but someone who volunteered to
read audiobooks did not volunteer to be a phone operator. Consent goes in the ledger.

### TTS: a collective voice

Train a multi-speaker VITS model from scratch with Piper, on recordings from
consenting volunteers, then synthesise from the **mean of the speaker embeddings**.
The operator's voice belongs to nobody in particular.

- *Bootstrap:* LJ Speech (about 24 hours, one LibriVox reader, public domain) to prove
  the training recipe. Not for release without consent.
- *Not allowed:* fine-tuning a stock Piper voice, which brings its training data along.
- *Integration:* Sloperator already loads Piper models, so this should only change
  `tts_model`.
- *Risk:* an averaged embedding may sound muffled or unstable. The fallback is the
  real speaker nearest the mean, if they agree.

### Speech encoder: routing from audio

Pretrain a 10–30M-parameter Conformer or Zipformer encoder with a CTC objective on
Common Voice (CC0) and LibriSpeech (CC BY, so this needs an exception to the
public-domain rule). Then, in order:

1. **Audio-to-intent routing.** Pool the encoder output and train it contrastively
   against department-description embeddings. This dual encoder skips ASR and keeps
   new departments a config change. A call could be routed without a transcript ever
   existing.
2. **ASR from the CTC head.** Replaces Moonshine only if routing accuracy on the eval
   set is no worse. LibriSpeech is read speech, so expect a domain gap on phone calls.
3. **Speech-input LM (research).** Project encoder states into the LM's embedding
   space, so it hears the caller directly. Needs paired speech and dialogue data and
   custom serving outside Ollama. Transcription only takes ~0.3 s per turn, so the
   case for this is curiosity, not latency.

*Exit for step 1:* it beats the ASR-plus-text router on the same eval set. Until then,
the text router stays.

## Paper

Ian may write this up, with all of us as possible authors, if we pretrain on
public-domain data ourselves. The argument: language models arrived as platform
technology, and this rewrites one as something people can own, inspect and run on a
computer they already have, while expecting that it may be recaptured anyway. The
ledger, ablations by provenance category, and the routing results would be the evidence.

**Limitation:** until the speech work lands, only the LM and router are
commons-trained. VAD, ASR and TTS are off the shelf, and we haven't audited their
training data.

## Open questions

- **How strong is the persona?** Does the operator mention the commons once per call,
  or whenever it sees an opening?
- **Names.** The model needs one, and so does the operator.
