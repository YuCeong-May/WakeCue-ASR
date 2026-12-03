# WakeCue-ASR: A Speech-LLM Framework for Enrollment-Free Wake-Word-Guided Target-Speaker Recognition in Complex Noisy Scenarios for Seamless Human-Machine Interaction

📄 **[Paper](https://arxiv.org/abs/2611.19844)** · 🤗 **[Model](https://huggingface.co/YuCeong-May/WakeCue-ASR)** · 🎙️ **[Demo](https://huggingface.co/spaces/YuCeong-May/WakeCue-ASR)**

## Model Architecture

![WakeCue-ASR model architecture, including the text-cue encoder, cross-attention-conditioned acoustic encoder, acoustic projector, and LLM decoder](assets/model.png)

WakeCue-ASR uses the wake-word text as a cue to identify the speaker who triggered the interaction. A text-cue encoder converts the wake word into contextual lexical representations, which interact with acoustic representations through cross-attention in a text-conditioned speech encoder. The resulting acoustic features are projected into the embedding space of a Qwen2.5-0.5B language model with LoRA adaptation. The LLM then generates the target speaker's command or an explicit rejection token in a single autoregressive decoding process.

The framework does not require speaker enrollment, an explicit voiceprint module, or manually specified wake-word boundaries.

At inference the Qwen LM receives the prompt below, the same Chinese prompt as
in training. `{cue}` is the text cue and `{audio}` the projected speech
features; the model's output starts right after `</audio>`. Line breaks are
added for readability.

```text
<|endoftext|>任务：目标说话人语音识别。线索词：{cue}。
只转录说出该线索词那个人的语音，忽略其他说话人。
输出格式为 <psok>线索词<peok>目标文本；
若目标文本不是线索词说话人所说，则输出 <psok>线索词<peok><reject/>；
若线索词未出现在音频中，则输出 <reject/>。
音频如下：<audio>{audio}</audio>
```

English translation (for reference; the model is only prompted in Chinese):

```text
<|endoftext|>Task: target-speaker speech recognition. Cue word: {cue}.
Transcribe only the speech of the person who says the cue word and ignore other speakers.
Output format: <psok>cue<peok>target text.
If the target text is not spoken by the cue-word speaker, output <psok>cue<peok><reject/>.
If the cue word does not appear in the audio, output <reject/>.
Audio:<audio>{audio}</audio>
```

## Training-Data Generation Pipeline

![WakeCue-ASR training-data generation pipeline showing speech synthesis, alignment, speaker pairing, and online mixture simulation](assets/data-pipeline.png)

1. **Speech synthesis** — Qwen3-TTS generates wake-word and command speech while preserving speaker identity from prompt recordings.
2. **Alignment and pairing** — Qwen3-ForcedAligner identifies wake-word and command boundaries. Same-speaker and different-speaker pairs form positive and rejection examples.
3. **Online simulation** — Target speech is mixed with interfering speakers, silence, and background noise under varied acoustic conditions.

**WakeCue-ASR** is designed for enrollment-free target-speaker ASR in noisy multi-talker scenes. It transcribes the command of the speaker who says the text cue and returns `<reject/>` when the cue is absent or the command comes from another speaker.

Example: one recording decoded with four cues. `hi colmo` and `你好天天` return
their speakers' commands; `小美小美` is rejected because its speaker gives no
command, and `小爱同学` because it is not in the audio.

[![Example video showing one recording decoded with four text cues](assets/example-video.png)](https://huggingface.co/YuCeong-May/WakeCue-ASR/resolve/main/assets/example-video.mp4)

## Inference

### Installation

Python 3.10 or later:

```bash
git clone https://github.com/YuCeong-May/WakeCue-ASR.git
cd WakeCue-ASR
pip install -r requirements.txt
```

For a specific CUDA build of PyTorch, install `torch` and `torchaudio` first
([pytorch.org](https://pytorch.org/get-started/locally/)). A GPU is optional
(about 1.5 s per 5 s clip on an Apple M3 CPU). The first run downloads
`model.pt` (1.6 GB, all weights including Qwen2.5-0.5B) from the
[model repository](https://huggingface.co/YuCeong-May/WakeCue-ASR); pass a
local copy with `--weights`.

### Command line

The input is Mandarin speech (resampled to 16 kHz mono; up to 20 s recommended)
and a text cue, usually the wake word (2-5 characters recommended). The demo's
examples are midea-test clips, each a wake word followed by a command:

```bash
hf download YuCeong-May/WakeCue-ASR --repo-type space --include "examples/*" --local-dir .
python infer.py --audio examples/midea_pos_2465.wav --cue 小美小美
```

Each input gives one JSON line:

```json
{"audio": "examples/midea_pos_2465.wav", "cue": "小美小美", "text": "小美小美播放一千零一夜故事", "rejected": false, "raw": "<psok>小美小美<peok>播放一千零一夜故事<|endoftext|>"}
```

`text` is the target speaker's transcript, including the cue. `rejected` is
`true` when there is no target speaker. `raw` is the decoder output:
`<psok>cue<peok>command`, `<psok>cue<peok><reject/>` when the command comes
from another speaker, or `<reject/>` when the cue is absent.

Separate wake-word and command recordings are joined in order, with no gap:

```bash
python infer.py --audio kws_5184.wav cmd_5184.wav --cue 小美小美
```

For many inputs, pass a JSON-lines list. `audio` is a path or a list of paths,
relative to the list file; other fields are copied to the output:

```
{"id": "pos_2465", "audio": "examples/midea_pos_2465.wav", "cue": "小美小美"}
{"id": "neg_5184", "audio": ["kws_5184.wav", "cmd_5184.wav"], "cue": "小美小美"}
```

```bash
python infer.py --list test.jsonl --output result.jsonl
```

`--device` defaults to `cuda` when it is available; `python infer.py --help`
lists all options.

### Python

From the repository root:

```python
from inference import WakeCueASR

asr = WakeCueASR.from_pretrained("YuCeong-May/WakeCue-ASR")  # or a local model.pt
asr.to("cuda")  # optional
out = asr.transcribe("examples/midea_pos_2465.wav", "小美小美")
print(out["text"], out["rejected"])
```

`transcribe` also accepts audio bytes or a `(waveform, sample_rate)` tuple.

## Results

### midea-test

midea-test, from the [Midea AI challenge](https://ai.midea.com/#/match-detail),
has 1838 smart-home wake-plus-command recordings with overlapping speech and
household noise (SNR -5 to 5 dB, at most two talkers at once). Values are in %:
pos-CER is the command CER on positive samples (a rejected positive counts as
deleting every character), FR and RR are the rejection rates on positive and
negative samples, and U = (100 - pos-CER + RR) / 2. B1-B6 are enrollment-free
baselines built from public pretrained models; the B2 threshold τ was tuned on
this test set. S1-S4 are the four training stages; the released model is S4.

| ID | System | pos-CER ↓ | FR ↓ | RR ↑ | U ↑ | Notes |
|---|---|---:|---:|---:|---:|---|
| B1 | Qwen3-ASR-1.7B | 32.21 | 0.00 | 0.00 | 33.89 | Direct ASR |
| B2 | CAM++ + Qwen3-ASR | 46.26 | 27.05 | 89.66 | 71.70 | Speaker gating & ASR; τ = 0.28 |
| B3 | Qwen2.5-Omni-7B | 44.04 | 28.01 | 21.73 | 38.85 | Audio-LLM prompting |
| B4 | MOSS-Transcribe-Diarize | 51.44 | 35.92 | 93.46 | 71.01 | Multi-talker ASR & text matching |
| B5 | WeSep + Qwen3-ASR | 73.99 | 1.25 | 29.11 | 27.56 | Speech separation & ASR |
| B6 | CocktailASR-1 | 29.19 | 9.60 | 66.67 | 68.74 | Wake segment as reference |
| S1 | WakeCue-ASR, Stage 1 (CTC) | 43.47 | 45.82 | 98.10 | 77.31 | Text-cue encoder |
| S2 | WakeCue-ASR, Stage 2 | 29.15 | 20.67 | 93.25 | 82.05 | LLM alignment |
| S3 | WakeCue-ASR, Stage 3 | 20.47 | 13.86 | 90.72 | 85.12 | Joint training |
| S4 | WakeCue-ASR, Stage 4 | **16.15** | **9.46** | 91.56 | **87.70** | Speaker supervision |

![Comparison of positive-sample CER, negative-sample rejection rate, and unified score on midea-test for six baselines and WakeCue-ASR after Stages 1 and 4](assets/results-midea-test.png)

### TS-Aishell

Two-speaker mixtures from AISHELL-1 and the AISHELL-2 test sets, 6000 per test
set. The cue is the first 2-5 characters of the target speaker's sentence.
CER / SER / reject rate in %:

| Test set | 2 chars | 3 chars | 4 chars | 5 chars |
|---|---|---|---|---|
| aishell1-ts | 4.21 / 20.32 / 0.92 | 2.69 / 17.08 / 0.35 | 2.09 / 15.23 / 0.32 | **1.83** / 13.90 / 0.57 |
| aishell-ios-ts | 11.56 / 44.55 / 3.67 | 8.77 / 38.73 / 3.12 | 7.22 / 34.32 / 4.47 | **6.34** / 29.25 / 7.58 |
| aishell-android-ts | 15.00 / 49.98 / 4.70 | 11.26 / 43.78 / 3.57 | 9.60 / 38.75 / 4.18 | **8.76** / 34.58 / 6.50 |
| aishell-mic-ts | 12.21 / 46.02 / 3.85 | 9.33 / 39.63 / 3.23 | 7.62 / 34.93 / 4.10 | **6.42** / 30.23 / 6.68 |
| aishell-mix-ts | 8.35 / 37.55 / 2.78 | 5.91 / 32.37 / 2.63 | 4.76 / 28.55 / 3.32 | **3.94** / 23.70 / 5.40 |

## License

[Apache-2.0](LICENSE)

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{WakeCueASR2026,
  author={Mei, Yuxiang and Yan, Yuchen and Xu, Dongxing and Gao, Yu and Long, Yanhua},
  journal={arXiv preprint arXiv:2611.19844},
  title={WakeCue-ASR: A Speech-LLM Framework for Enrollment-Free Wake-Word-Guided Target-Speaker Recognition in Complex Noisy Scenarios for Seamless Human-Machine Interaction},
  year={2026},
  url={https://arxiv.org/pdf/2611.19844v2}
}
```
