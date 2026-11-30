"""PhonoNet dashboard - Roman Urdu hate-speech detection under spelling noise.   Run:  streamlit run app.py"""
import os, json
import numpy as np, pandas as pd, streamlit as st, altair as alt
import analysis as A
from settings import STUDENT_NAME, COURSE
from text_utils import inject_noise, highlight_html, diff_html, top_words

BASE = os.path.dirname(os.path.abspath(__file__))
EXPORT, DATA = os.path.join(BASE, "export"), os.path.join(BASE, "data")
SEVS = A.SEVS
st.set_page_config(page_title="PhonoNet | Roman Urdu hate-speech demo", page_icon="🛡️", layout="wide")

# ============================================================================= look & feel
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg,#0f2a4a 0%,#1f4e8c 60%,#2f7fc1 100%); color:#fff; padding:26px 32px;
       border-radius:14px; margin-bottom:18px;}
.hero h1 {color:#fff; margin:0 0 6px 0; font-size:2.0rem; line-height:1.2;}
.hero p {color:#dbe8f7; margin:0; font-size:1.02rem;}
.badge {display:inline-block; padding:4px 14px; border-radius:999px; font-weight:600; font-size:0.9rem; color:#fff;}
.badge-hate {background:#c0392b;} .badge-ok {background:#1e8449;}
.card-title {font-weight:700; font-size:1.08rem; margin-bottom:4px; color:#1f4e8c;}
.step {border:1px solid #e3e8ef; border-radius:12px; padding:14px 16px; background:#f7faff; color:#1b2733; height:100%;}
.step b {color:#1f4e8c;}
.kpi {font-size:1.9rem; font-weight:700; color:#1f4e8c; line-height:1.2;}
</style>
""", unsafe_allow_html=True)

def show_df(d):
    try: st.dataframe(d, hide_index=True, use_container_width=True)
    except TypeError: st.dataframe(d, hide_index=True, width="stretch")

def show_chart(c):
    try: st.altair_chart(c, use_container_width=True)
    except TypeError: st.altair_chart(c, width="stretch")

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def badge(label):
    hate = ("hate" in label.lower()) or ("offens" in label.lower())
    return f'<span class="badge {"badge-hate" if hate else "badge-ok"}">{label}</span>'

# ============================================================================= cached loaders
@st.cache_resource(show_spinner="Loading models (TensorFlow start-up takes a few seconds)...")
def load_models():
    import model_utils as mu
    models = {"PhonoNet": mu.PhonoNetBundle(EXPORT)}
    if os.path.exists(os.path.join(EXPORT, "tfidf_char_lr.joblib")):
        models["TF-IDF char + LR"] = mu.TfidfBundle(EXPORT)
    return models

@st.cache_data
def load_config():
    return json.load(open(os.path.join(EXPORT, "config.json"), encoding="utf-8"))

@st.cache_data
def load_examples():
    p = os.path.join(EXPORT, "examples.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []

@st.cache_data
def load_results():
    return A.load_per_run(DATA)

# ============================================================================= pages
def page_home():
    hero("PhonoNet", "Spelling-noise-robust hate-speech detection for Roman Urdu - a character-level deep-learning model")
    cards = [("Parameters", "0.21 M", "XLM-RoBERTa: 278 M"), ("Clean macro-F1", "0.862", "XLM-RoBERTa: 0.873"),
             ("F1 kept at noise 0.5", "94.1 %", "XLM-RoBERTa: 91.1 %"), ("Batch throughput (GPU)", "1,909 / s", "XLM-RoBERTa: 260 / s")]
    for col, (label, value, sub) in zip(st.columns(4), cards):
        with col, st.container(border=True):
            st.caption(label); st.markdown(f'<div class="kpi">{value}</div>', unsafe_allow_html=True); st.caption(sub)
    st.write("")
    st.subheader("The problem")
    st.markdown("Roman Urdu (Urdu typed in Latin letters) has **no standard spelling**: *theek* is also written *thek*, *thk* or *theeek*. "
                "Pretrained transformers cut such words into unrelated sub-word pieces, so small spelling changes can confuse them.")
    st.subheader("What this project does")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="step"><b>1. Train on clean text</b><br>PhonoNet reads raw <b>characters</b>: '
                'Embedding → parallel CNNs → BiLSTM → masked attention → softmax.</div>', unsafe_allow_html=True)
    s2.markdown('<div class="step"><b>2. Corrupt the test text</b><br>Synthetic phonetic-inspired noise: similar-sound swaps, '
                'vowel deletion, letter repetition at six severities (0.0 to 0.5).</div>', unsafe_allow_html=True)
    s3.markdown('<div class="step"><b>3. Compare robustness</b><br>PhonoNet vs fine-tuned XLM-RoBERTa, three ablation variants and '
                'two TF-IDF baselines, 5 training seeds each.</div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Main findings")
    st.markdown("""
- **Accuracy:** XLM-R and PhonoNet are statistically indistinguishable in absolute macro-F1 at every noise level.
- **Robustness:** PhonoNet loses less F1 as noise grows (5.9 % vs 8.9 % over the full range; smaller drop in all five seeds from noise 0.2 upward).
- **Ablation:** removing the CNN or the BiLSTM lowers F1 by 1.3 - 7.7 points, so these components contribute.
- **Honest result:** a TF-IDF *character n-gram* + logistic regression is stronger than PhonoNet at every noise level, so most of the robustness comes from *character-level information*, not from the deep architecture itself.
- **Cost:** PhonoNet is about 1,300× smaller and has higher batch throughput, but not a lower single-post CPU latency.
""")
    with st.expander("Limitations (read before presenting)"):
        st.markdown("The noise is synthetic and was not validated against real misspellings; each neural model was trained five times; "
                    "one dataset (RUHSOLD, 1,202 test posts); latency was measured once with uncompiled inference.")
    st.caption("Research demo. The models make mistakes and must not be used for real moderation decisions.")

def page_demo():
    hero("Live demo", "Type a Roman Urdu post, add spelling noise, and watch how the models react.")
    try:
        models, cfg = load_models(), load_config()
    except Exception as e:
        st.error(f"Could not load the exported model files from `export/`: {e}"); return
    names = cfg.get("class_names", ["class 0", "class 1"])
    ex = load_examples()
    st.warning("Content warning: the dataset is about hate speech, so the examples may contain abusive or offensive language.")
    with st.container(border=True):
        left, right = st.columns([3, 2], gap="large")
        opts = ["(type my own)"] + [f'{names[e["label"]]}:  {e["text"][:70]}' for e in ex]
        with left:
            choice = st.selectbox("Pick a test-set example or type your own post", opts)
            default = "" if choice == opts[0] else ex[opts.index(choice) - 1]["text"]
            text = st.text_area("Roman Urdu post", value=default, height=100, key=f"txt_{choice}",
                                placeholder="e.g. tum bohat ghatiya insan ho")
        with right:
            sev = st.select_slider("Noise severity s", options=SEVS, value=0.3)
            seed = st.number_input("Noise seed", 0, 9999, 42)
            sel = st.multiselect("Models", list(models), default=list(models))
        if st.button("Analyze", type="primary"):
            st.session_state["analyzed"] = True
    if not st.session_state.get("analyzed") or not text.strip() or not sel:
        st.info("Choose an example (or type a post), set the noise level and press **Analyze**. After that, moving the slider updates the results live.")
        return
    noisy = inject_noise([text], sev, int(seed))[0] if sev > 0 else text

    st.subheader("1. The post before and after noise")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.caption("Original"); st.markdown(f'<div style="font-size:1.05rem;line-height:2rem">{text}</div>', unsafe_allow_html=True)
    with c2, st.container(border=True):
        st.caption(f"After noise (s = {sev}, changed words highlighted)"); st.markdown(diff_html(text, noisy), unsafe_allow_html=True)

    st.subheader("2. Model predictions")
    for col, mname in zip(st.columns(len(sel)), sel):
        b = models[mname]
        pc, pn = b.predict_proba([text])[0], b.predict_proba([noisy])[0]
        with col, st.container(border=True):
            st.markdown(f'<div class="card-title">{mname}</div>', unsafe_allow_html=True)
            ca, cb = st.columns(2)
            for cx, tag, p in [(ca, "Clean input", pc), (cb, "After noise", pn)]:
                with cx:
                    st.caption(tag); st.markdown(badge(names[int(p.argmax())]), unsafe_allow_html=True)
                    st.progress(float(p.max()), text=f"confidence {p.max():.1%}")
            if pc.argmax() != pn.argmax():
                st.error("Noise flipped the prediction")
            else:
                st.success(f"Prediction unchanged ({(pn[pc.argmax()] - pc[pc.argmax()]) * 100:+.1f} points confidence)")

    if "PhonoNet" in sel:
        st.subheader("3. Where PhonoNet looks (attention)")
        st.caption("Each character gets an attention weight; weights are summed per word. Darker = more attention. Padding is masked out.")
        pn_model = models["PhonoNet"]
        a1, a2 = st.columns(2)
        for cx, tag, t in [(a1, "Clean text", text), (a2, "Noisy text", noisy)]:
            w = pn_model.attention(t)
            with cx, st.container(border=True):
                st.caption(tag); st.markdown(highlight_html(t, w), unsafe_allow_html=True)
                st.caption("Top words: " + ", ".join(f"{k} ({v:.2f})" for k, v in top_words(t, w)))
        with st.expander("Under the hood: how PhonoNet processes this post, step by step"):
            d = pn_model.details(noisy)
            st.markdown("**Step 1 - characters → integer ids** (first 24 characters of the noisy post)")
            chars = pd.DataFrame({"Character": list(noisy[:24]), "Index": [str(i) for i in d["ids"][:24]]}).T
            chars.columns = [str(i + 1) for i in range(chars.shape[1])]
            show_df(chars.reset_index().rename(columns={"index": "Row"}))
            st.markdown("""
**Step 2 - tensors flowing through the network** (T = 128 positions)

| Stage | Shape | What happens |
|---|---|---|
| Input ids | (128) | post padded with zeros / cut at 128 characters |
| Embedding | (128 × 64) | each character becomes a learned 64-d vector |
| 3 × Conv1D + concat | (128 × 192) | detects 3-, 4- and 5-character patterns |
| BiLSTM | (128 × 128) | reads the post in both directions |
| Masked attention | (128) → context (128) | weighted sum of positions; padding gets weight 0 |
| Dense 64 + ReLU + Dropout | (64) | combines the features |
| Dense 2 + softmax | (2) | class probabilities |
""")
            st.markdown("**Step 3 - output**")
            show_df(pd.DataFrame({"Class": names, "Logit": np.round(d["logits"], 3), "Probability": np.round(d["probs"], 3)}))

    st.subheader("4. Robustness sweep for this post")
    rows = []
    for mname in sel:
        for s in SEVS:
            if s == 0:
                p = float(models[mname].predict_proba([text])[0][0])
            else:
                p = float(np.mean([models[mname].predict_proba(inject_noise([text], s, sd))[0][0] for sd in (42, 43, 44)]))
            rows.append({"Model": mname, "Noise severity": s, "P": p})
    sw = pd.DataFrame(rows)
    line = alt.Chart(sw).mark_line(point=True).encode(
        x=alt.X("Noise severity:Q"), y=alt.Y("P:Q", title=f"P({names[0]})", scale=alt.Scale(domain=[0, 1])),
        color="Model:N", tooltip=["Model", "Noise severity", alt.Tooltip("P:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
    show_chart((line + rule).properties(height=300))
    st.caption(f"Probability that the post is '{names[0]}' (average of 3 noise seeds). Above the dashed line = predicted '{names[0]}'. "
               "Research demo only - not for real moderation decisions.")

def page_results():
    hero("Experimental results", "All numbers come from the five-seed experiments reported in the paper.")
    try:
        pr = load_results()
    except Exception as e:
        st.error(f"Result CSVs not found in `data/`: {e}"); return
    t1, t2, t3, t4 = st.tabs(["Noise robustness", "Ablation", "Statistics", "Efficiency"])
    with t1:
        default = ["TFIDF-Char-LR", "Char-CNN", "Char-BiLSTM-Attn", "PhonoNet-masked", "XLM-R"]
        keys = st.multiselect("Models", list(A.NAMES), default=default, format_func=lambda k: A.NAMES[k])
        ci = st.checkbox("Show 95 % confidence band (neural models, 5 training seeds)")
        if keys:
            rows = []
            for k in keys:
                d = A.mean_sd_ci(pr, k); d["Model"] = A.NAMES[k]; rows.append(d)
            d = pd.concat(rows); d["lo"] = d["mean"] - d["ci"]; d["hi"] = d["mean"] + d["ci"]
            names_ = [A.NAMES[k] for k in keys]
            color = alt.Color("Model:N", scale=alt.Scale(domain=names_, range=[A.COLORS[n] for n in names_]))
            base = alt.Chart(d).encode(x=alt.X("severity:Q", title="Noise severity (s)"), color=color)
            line = base.mark_line(point=True).encode(y=alt.Y("mean:Q", title="Macro-F1", scale=alt.Scale(zero=False)),
                                                     tooltip=["Model", "severity", alt.Tooltip("mean:Q", format=".4f")])
            layers = [base.mark_area(opacity=0.15).encode(y=alt.Y("lo:Q", scale=alt.Scale(zero=False)), y2="hi:Q"), line] if ci else [line]
            show_chart(alt.layer(*layers).properties(height=380))
            tbl = A.summary_table(pr, keys)
            show_df(tbl)
            bar = alt.Chart(tbl).mark_bar().encode(
                x=alt.X("Retained (%):Q", scale=alt.Scale(domain=[80, 100])), y=alt.Y("Model:N", sort="-x"),
                color=alt.Color("Model:N", legend=None, scale=alt.Scale(domain=names_, range=[A.COLORS[n] for n in names_])),
                tooltip=["Model", "Retained (%)"]).properties(height=60 + 34 * len(keys), title="Share of clean F1 retained at noise 0.5")
            show_chart(bar)
    with t2:
        st.markdown("Each row removes components of PhonoNet. All neural variants share the same training settings (5 seeds, mean ± std).")
        ab = A.ablation_table(pr)
        show_df(ab.drop(columns=["_clean", "_noisy"]))
        long = pd.concat([ab[["Model"]].assign(Condition="Clean text", F1=ab["_clean"]),
                          ab[["Model"]].assign(Condition="Noise 0.5", F1=ab["_noisy"])])
        ch = alt.Chart(long).mark_bar().encode(x=alt.X("Model:N", sort=None, title=None), xOffset="Condition:N",
                                               y=alt.Y("F1:Q", scale=alt.Scale(domain=[0.7, 0.9]), title="Macro-F1"),
                                               color="Condition:N", tooltip=["Model", "Condition", alt.Tooltip("F1:Q", format=".3f")])
        show_chart(ch.properties(height=340))
        st.info("Reading: removing the convolution (Char-BiLSTM-Attn) costs the most; the padding mask changes little (+0.3 to +0.7 points, significant only on clean text).")
    with t3:
        gap, deg = A.paired_tables(pr)
        st.markdown("**Is PhonoNet more accurate than XLM-R?** Paired t-test over the 5 training seeds, per noise level.")
        show_df(gap)
        st.caption("No gap is significant (p > 0.05) → the two models are statistically indistinguishable in absolute F1.")
        st.markdown("**Does PhonoNet lose less F1 than XLM-R?** Drop = clean F1 − F1 at that noise level.")
        show_df(deg)
        st.caption("From noise 0.2 upward the drop is smaller for PhonoNet in all five seed pairs (p ≤ 0.009, not corrected for multiple tests).")
    with t4:
        e = A.efficiency_table(DATA)
        if e is None:
            st.info("`data/efficiency_results.csv` not found.")
        else:
            show_df(e.round(2))
            st.caption("Tesla T4 GPU / 4-core CPU. Latency: one post, median of 100 runs, uncompiled inference. Throughput: batches of 64 posts.")
            lat = alt.Chart(e).mark_bar().encode(x=alt.X("model:N", title=None, sort=None),
                                                 y=alt.Y("latency_ms_b1:Q", scale=alt.Scale(type="log"), title="ms per post (log scale)"),
                                                 color=alt.Color("model:N", legend=None), column=alt.Column("device:N", title="Device"),
                                                 tooltip=["model", "device", alt.Tooltip("latency_ms_b1:Q", format=".1f")]).properties(height=240, width=230)
            thr = alt.Chart(e).mark_bar().encode(x=alt.X("model:N", title=None, sort=None),
                                                 y=alt.Y("throughput_sps_b64:Q", scale=alt.Scale(type="log"), title="posts per second (log scale)"),
                                                 color=alt.Color("model:N", legend=None), column=alt.Column("device:N", title="Device"),
                                                 tooltip=["model", "device", alt.Tooltip("throughput_sps_b64:Q", format=",.0f")]).properties(height=240, width=230)
            st.altair_chart(lat); st.altair_chart(thr)

def page_arch():
    hero("PhonoNet architecture", "Embedding → parallel CNNs → BiLSTM → masked attention → dense softmax (210,499 parameters)")
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontname="Helvetica", fontsize=11];
 A [label="Input post\\nraw characters (max 128)"];
 B [label="Character embedding\\n64-d"];
 C [label="3 parallel Conv1D\\nkernel 3 / 4 / 5, 64 filters\\n+ Spatial Dropout 0.2"];
 D [label="Bidirectional LSTM\\n64 units per direction"];
 E [label="Additive attention\\n(padding masked)"];
 F [label="Dense 64 (ReLU)\\n+ Dropout 0.3"];
 G [label="Dense 2 + softmax", fillcolor="#e8f7e8"];
 A -> B -> C -> D -> E -> F -> G; }""")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Layer by layer (from the loaded model)")
        try:
            show_df(pd.DataFrame(load_models()["PhonoNet"].layer_table()))
        except Exception as e:
            st.info(f"Layer table needs the exported model: {e}")
    with right:
        st.subheader("Training setup")
        show_df(pd.DataFrame({"Setting": ["Optimizer", "Learning rate", "Batch size", "Loss", "Early stopping", "Max epochs", "Dropout"],
                              "Value": ["Adam", "1e-3", "32", "Cross-entropy", "Validation loss, patience 3", "15", "0.2 (spatial) / 0.3 (dense)"]}))
    st.subheader("ANN / deep-learning concepts used")
    show_df(pd.DataFrame({
        "Block": ["Embedding", "Parallel CNNs", "BiLSTM", "Attention", "Dropout / early stopping", "Adam + cross-entropy"],
        "Concept": ["Learned dense representation of each character", "Local character n-gram detectors (3, 4, 5 characters)",
                    "Sequence model reading left-to-right and right-to-left", "Learns which characters / words matter; padding masked",
                    "Regularisation against over-fitting", "Gradient-based optimisation of the classification loss"]}))
    st.caption("Data: RUHSOLD coarse-grained, 8,008 posts split 70/15/15. Models are trained on clean text only and tested on noisy copies.")

# ============================================================================= navigation
PAGES = {"🏠  Home": page_home, "🔬  Live demo": page_demo, "📊  Results": page_results, "🧠  Architecture": page_arch}
with st.sidebar:
    st.markdown("### 🛡️ PhonoNet")
    st.caption("Roman Urdu hate-speech detection under spelling noise")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    try:
        c = load_config(); st.caption(f"Demo checkpoint: seed 42, clean macro-F1 {c.get('test_macro_f1_clean', '-')}")
    except Exception:
        pass
    st.caption(f"**{STUDENT_NAME}**\n\n{COURSE}")
PAGES[page]()