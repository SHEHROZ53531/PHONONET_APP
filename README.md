# PhonoNet: Roman Urdu hate-speech detection under spelling noise

Interactive demo for the paper **"PhonoNet: A Lightweight Character-Level Model for Robust Roman Urdu Hate-Speech Classification under Spelling Noise"**
(semester project, Artificial Neural Networks & Deep Learning).

Roman Urdu has no standard spelling (*theek*, *thek*, *thk*), which breaks the sub-word vocabularies of pretrained transformers.
PhonoNet reads raw characters with **Embedding → parallel CNNs → BiLSTM → masked attention → softmax** (0.21 M parameters)
and is compared with fine-tuned XLM-RoBERTa (278 M parameters), three ablation variants and two TF-IDF baselines on the
RUHSOLD corpus under six levels of synthetic spelling noise.

## What the app shows
| Page | Content |
|---|---|
| Home | Problem, method and main findings |
| Live demo | Type a post, add noise (severity 0.0 - 0.5), compare PhonoNet and a TF-IDF model, see character attention |
| Results | Noise-robustness curves, ablation, paired statistics, inference cost |
| Architecture | Network diagram, layer table, ANN/DL concepts |

## Run it
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Python 3.10 - 3.12 is recommended (TensorFlow).

## Repository layout
```
app.py            Streamlit dashboard
analysis.py       result tables and statistics (pandas / scipy)
text_utils.py     noise generator, character encoder, attention highlighting
model_utils.py    PhonoNet architecture and model loading
settings.py       name and course shown in the app
export/           trained PhonoNet weights, encoder, TF-IDF model, config, demo examples
data/             experiment results (CSV) used by the Results page
.streamlit/       theme configuration
```

## Main findings (5 training seeds, 3 noise seeds)
- XLM-RoBERTa and PhonoNet are statistically indistinguishable in absolute macro-F1 at every noise level (0.873 vs 0.862 on clean text, 0.796 vs 0.811 at severity 0.5).
- PhonoNet loses less F1 across the full range (5.9 % vs 8.9 %), with a smaller drop in all five seed pairs from severity 0.2 upward (paired p <= 0.009, uncorrected).
- Removing the CNN or the BiLSTM lowers F1 by 1.3 - 7.7 points.
- A TF-IDF character n-gram + logistic regression scores higher than PhonoNet at every severity, so most robustness comes from character-level information, not the deep architecture itself.
- PhonoNet is about 1,300x smaller and has 7 - 10x the batch throughput of XLM-RoBERTa, but not a lower single-post CPU latency.

## Limitations
Synthetic noise (not validated against real misspellings), five runs per neural model, one dataset (1,202 test posts), latency measured once with uncompiled inference.
The model in `export/` is a single training run (seed 42), so its numbers differ slightly from the five-seed means above.

## Data and ethics
Data: **RUHSOLD** (Rizwan et al., EMNLP 2020) - https://github.com/haroonshakeel/roman_urdu_hate_speech .
The dataset contains abusive and offensive language by design; `export/examples.json` holds a few test posts for the demo.
This is a research demo: the models make mistakes and must not be used for real moderation decisions.

Author: Shahroz Khalid
