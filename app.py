import os, re, glob
import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel, pipeline

# ----------------------------
# App config
# ----------------------------
st.set_page_config(page_title="Policy Compliance Assistant", layout="wide")
st.title("🛡️ Policy Compliance Assistant")
st.caption("Describe an action. I’ll read your policy library and return a verdict + citations.")

# ----------------------------
# Zero-shot classification (context inference)
# ----------------------------
@st.cache_resource(show_spinner=False)
def load_zsc():
    """
    Use a public, accessible NLI model for zero-shot classification.
    """
    try:
        return pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    except Exception:
        return pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1")

zsc = load_zsc()

CHANNEL_LABELS = [
    "email", "instant messaging", "cloud storage", "public post",
    "external vendor system", "physical media", "internal system"
]
DATA_LABELS = ["Public", "Internal", "Confidential", "Restricted"]
ACTION_LABELS = ["share", "send", "store", "print", "export", "back up", "upload"]

def zsc_top(text: str, labels):
    out = zsc(text, candidate_labels=labels, multi_label=True)
    ranked = sorted(zip(out["labels"], out["scores"]), key=lambda x: -x[1])
    return ranked[0][0], ranked

def infer_context(user_text: str):
    channel, channel_ranked = zsc_top(user_text, CHANNEL_LABELS)
    data_class, data_ranked = zsc_top(user_text, DATA_LABELS)
    action, action_ranked = zsc_top(user_text, ACTION_LABELS)
    return {
        "channel": channel, "data_class": data_class, "action": action,
        "channel_scores": channel_ranked, "data_scores": data_ranked, "action_scores": action_ranked
    }

def rule_precheck(user_text: str):
    """
    Quick, scalable policy checks derived from your policy §3.
    Returns (verdict, reason) or (None, None) to let RAG handle it.
    """
    ctx = infer_context(user_text)
    channel = ctx["channel"]
    data_class = ctx["data_class"]

    needs_encryption = data_class in {"Confidential", "Restricted"}
    risky_channel = channel in {"email", "instant messaging", "cloud storage", "external vendor system"}
    mentions_encryption = ("encrypt" in user_text.lower()) or ("encrypted" in user_text.lower())

    if channel == "public post" and needs_encryption:
        return ("Violation", "Sharing Confidential/Restricted data to a public channel is prohibited (see §3.1–3.3).")

    if needs_encryption and risky_channel and not mentions_encryption:
        return ("Violation", "Confidential/Restricted data over email/IM/storage must be encrypted (see §3.1–3.2).")

    return (None, None)

# ----------------------------
# Embedding backend
# ----------------------------
@st.cache_resource(show_spinner=True)
def load_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name)
    mdl.eval()
    return tok, mdl

tokenizer, model = load_embedder()

def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

@torch.no_grad()
def embed_texts(texts):
    enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    out = model(**enc)
    pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
    return torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()

# ----------------------------
# Load policies & build embeddings
# ----------------------------
@st.cache_resource(show_spinner=True)
def load_index(policy_dir: str = "policies"):
    docs, corpus = [], []
    paths = sorted(glob.glob(os.path.join(policy_dir, "*.md")) + glob.glob(os.path.join(policy_dir, "*.txt")))
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except Exception as e:
            st.warning(f"Could not read {path}: {e}")
            continue
        chunks = re.split(r"\n\s*\n", content.strip())
        for i, chunk in enumerate(chunks):
            text = " ".join(chunk.split())
            if len(text) < 40:
                continue
            docs.append({"file": os.path.basename(path), "chunk_id": i, "text": text})
            corpus.append(text)
    if not corpus:
        return np.zeros((0, 384), dtype=np.float32), []
    emb = embed_texts(corpus)
    return emb, docs

EMB, DOCS = load_index()

# ----------------------------
# Keyword flags & helpers
# ----------------------------
NEGATIVE_TERMS = {"prohibited", "must not", "forbidden", "not allowed", "strictly prohibited", "disallowed"}
REQUIRED_TERMS = {"must", "required", "shall", "needs to", "mandatory"}
ALLOW_TERMS = {"may", "permitted", "allowed", "authorized"}

def _flags(text: str):
    t = text.lower()
    neg = any(x in t for x in NEGATIVE_TERMS)
    req = any(re.search(rf"\b{re.escape(x)}\b", t) for x in REQUIRED_TERMS)
    allow = any(re.search(rf"\b{re.escape(x)}\b", t) for x in ALLOW_TERMS)
    return neg, req, allow

# ----------------------------
# Retrieval & verdict decision
# ----------------------------
def retrieve(query: str, k: int = 5):
    if EMB.shape[0] == 0:
        return []
    qv = embed_texts([query])[0]
    sims = EMB @ qv
    idx = np.argsort(-sims)[:k]
    hits = []
    for i in idx:
        doc = DOCS[i]
        sim = float(sims[i])
        neg, req, allow = _flags(doc["text"])
        hits.append({"doc": doc, "sim": sim, "neg": neg, "req": req, "allow": allow})
    return hits

def decide_verdict(hits, hi: float = 0.38, lo: float = 0.28) -> str:
    strong = [h for h in hits if h["sim"] >= hi]
    weak   = [h for h in hits if lo <= h["sim"] < hi]

    if any(h["neg"] for h in strong):
        return "Violation"
    if any(h["allow"] and not h["neg"] for h in strong):
        return "Not a Violation"
    if any(h["neg"] for h in weak):
        return "Potential Violation"
    if any(h["req"] for h in (strong + weak)):
        return "Potential Violation"
    return "Not a Violation"

# ----------------------------
# Streamlit UI
# ----------------------------
left, right = st.columns([2, 3])

with left:
    st.subheader("Ask a question")
    user_q = st.text_area(
        "Describe the action (e.g., “Can I email a spreadsheet with customer SSNs to a vendor?”)",
        height=130,
        placeholder="Is it okay if I send confidential customer data over email without encryption?"
    )
    top_k = st.slider("How many policy snippets to consult", 3, 10, 5)
    hi = st.slider("Strong match threshold (higher = stricter)", 0.30, 0.60, 0.38, step=0.01)
    lo = st.slider("Weak match threshold", 0.10, 0.50, 0.28, step=0.01)
    run = st.button("Check Policy", type="primary")

    st.markdown("#### Library status")
    st.write(f"• Files indexed: **{len(set([d['file'] for d in DOCS]))}**")
    st.write(f"• Snippets indexed: **{len(DOCS)}**")
    if len(DOCS) == 0:
        st.warning("No policy files found. Add .md or .txt files to the `policies/` folder and rerun.")

with right:
    st.subheader("Result")
    if run:
        if not user_q.strip():
            st.warning("Please enter a question or action.")
        elif len(DOCS) == 0:
            st.error("No policies found to search.")
        else:
            # 1️⃣ Zero-shot pre-check
            pre_verdict, pre_reason = rule_precheck(user_q)

            # 2️⃣ Retrieve snippets
            hits = retrieve(user_q, k=top_k)

            # 3️⃣ Combine both
            if pre_verdict:
                verdict = pre_verdict
                reason = pre_reason
            else:
                verdict = decide_verdict(hits, hi=hi, lo=lo)
                reason = "Verdict is based on similarity to your question and explicit policy language."

            badge = {
                "Violation": "❌ Violation",
                "Potential Violation": "⚠️ Potential Violation",
                "Not a Violation": "✅ Not a Violation",
            }[verdict]

            st.markdown(f"### {badge}")
            st.write(f"**Reasoning:** {reason}")
            st.divider()

            st.markdown("#### Relevant policy snippets")
            for h in hits:
                doc = h["doc"]
                st.markdown(
                    f"**{doc['file']}** — snippet #{doc['chunk_id']}  \n"
                    f"_Similarity: {h['sim']:.2f}_"
                )
                st.write(doc["text"])
                tags = []
                if h["neg"]: tags.append("🚫 prohibition")
                if h["allow"]: tags.append("✅ allowed")
                if h["req"]: tags.append("📌 requirement")
                if tags:
                    st.caption(" / ".join(tags))
                st.markdown("---")

            st.caption("Note: Demo heuristic. Always review the cited sections.")
