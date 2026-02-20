# Activation X-Ray — What This Software Does

## The Short Version

Activation X-Ray lets you **look inside a language model's brain** while it processes text. When you type a sentence like "The cat sat on the mat", the model transforms it through 12 layers of processing before producing an output. This tool captures and visualizes what happens at every step.

---

## What Is an "Activation"?

When a language model reads your text, it converts each word into a long list of numbers (a **vector**). For GPT-2, each word becomes a list of 768 numbers. These numbers are the model's internal representation of that word — its "thoughts" about what the word means in context.

```
"cat" --> [0.23, -1.47, 0.89, 0.02, ..., -0.56]  (768 numbers)
"sat" --> [1.12, -0.33, 0.45, 1.78, ...,  0.91]  (768 numbers)
```

These lists of numbers are called **activations**. They change at every layer as the model refines its understanding.

---

## How a Language Model Processes Text

```
Your text: "The cat sat on the mat"

        Layer 0   (raw word meanings, no context yet)
           |
        Layer 1   (starts connecting words)
           |
        Layer 2   (builds phrase structure)
           |
          ...
           |
        Layer 11  (final understanding, ready to predict next word)
           |
        Output: "and" (predicted next word)
```

At each layer, two things happen:

1. **Attention** — the model decides which words should "talk to" each other.
   Example: "sat" might pay attention to "cat" (to know WHO sat).

2. **MLP (Feed-Forward Network)** — the model transforms the information.
   Think of it as the model "thinking" about what it learned from the attention step.

The output of each layer is added back to the input (called the **residual stream**), like building up layers of understanding.

---

## What Each Part of the Dashboard Shows

### Tab 1: Layer Heatmaps

**What you see:** A grid of colored cells. Each row is one of the 768 internal dimensions, each column is a word from your input.

**What it means:** Bright colors = the model is using that dimension strongly for that word. This shows the raw internal representation — which "features" the model activates for each word.

**The magnitude summary** at the bottom shows which words the model finds most "interesting" (higher values = more neural activity for that word).

```
              The    cat    sat    on    the    mat
Dim 0:       [low]  [high] [low]  [low] [low]  [mid]
Dim 1:       [mid]  [low]  [high] [low] [mid]  [low]
Dim 2:       [low]  [mid]  [mid]  [high][low]  [high]
  ...
```

### Tab 2: Activation Geometry

**What you see:** A 3D scatter plot where each dot is a different sentence, colored by category (math, code, emotion, facts, narrative).

**What it means:** The model organizes different types of text into different regions of its internal space. If math prompts cluster together and far from emotion prompts, the model has learned that these are fundamentally different types of input.

**Why it matters:** This shows the model genuinely understands categories — it isn't just matching keywords. "2 + 2 equals" and "The integral of sin(x)" end up near each other because the model recognizes both as mathematical, even though they share no words.

**The layer slider** lets you watch clusters form: at early layers, everything is mixed together. By later layers, categories separate clearly.

```
Early layers:                    Late layers:

    * * * *                        ** **    (math cluster)
  * * * * * *
    * * * *                      ** **      (code cluster)

                                    ** **   (emotion cluster)
(all mixed together)            (separated by meaning)
```

### Tab 3: Layer Flow

Shows how the model's representation changes as it moves through the layers.

- **Similarity Matrix:** A heatmap showing how similar each layer's output is to every other layer. If layer 3 and layer 4 are very similar, the model didn't change much at that step. If they're very different, something big happened.

- **Consecutive Similarity:** A line chart showing the similarity between each layer and the next one. Dips indicate layers where the model makes big transformations — these are often the most important layers.

- **Norm Progression:** How "loud" the activations are at each layer (their magnitude). Growing norms mean the model is building up confidence in its representation.

- **Activation Trajectory:** The path your sentence takes through the model's internal space, visualized by compressing 768 dimensions down to 2D or 3D. Shows the "journey" from raw text to final understanding.

```
Layer 0 (start)
  \
   \___  Layer 3 (big turn = big transformation)
       \
        \__ Layer 7
            \
             \_ Layer 11 (end)
```

### Tab 4: Attention Patterns

**What you see:** A grid showing which words "attend to" which other words.

**What it means:** At each layer, the model has 12 "attention heads" — each one looks for different relationships between words. One head might connect subjects to verbs ("cat" <-> "sat"), another might connect articles to nouns ("the" <-> "cat").

**Reading the heatmap:** Bright cell at row "sat", column "cat" means the model at that position ("sat") is strongly looking at "cat" when building its representation.

**Mean Attention** averages all 12 heads to show the overall attention pattern.

---

## Key Technical Terms (Simple Definitions)

| Term | Simple Meaning |
|------|----------------|
| **Activation** | The list of numbers representing a word at a specific layer — the model's internal "thought" about that word |
| **Layer** | One step of processing. GPT-2 has 12 layers, like 12 stages of understanding |
| **Attention Head** | A mechanism that decides which words should influence each other. Each layer has 12 heads looking for different relationships |
| **Residual Stream** | The main "highway" of information through the model. Each layer reads from it and adds its contribution back |
| **MLP (Multi-Layer Perceptron)** | The "thinking" part of each layer — transforms the information after attention connects the words |
| **Embedding** | The initial conversion of a word into numbers (before any layers process it) |
| **Dimension (d_model)** | How many numbers are in each word's representation. GPT-2 uses 768 dimensions |
| **Token** | A word or word-piece. "unhappy" might become two tokens: "un" + "happy" |
| **PCA** | A way to compress many dimensions (768) down to 2 or 3 so we can visualize them. Keeps the most important variation |
| **Cosine Similarity** | A measure of how "similar" two vectors are (1.0 = identical direction, 0 = unrelated, -1 = opposite) |
| **L2 Norm** | The "length" or magnitude of a vector — how strong the activation is overall |
| **Mean Pooling** | Averaging across all words to get one vector representing the whole sentence |
| **Superposition** | The model encodes more concepts than it has dimensions, so concepts overlap — like writing multiple messages on the same page in different colors |

---

## What This Tool Can and Cannot Tell You

### What it CAN show:
- How the model organizes different types of text internally
- Which layers make the biggest transformations
- Which words attend to which (attention patterns)
- How "active" the model is at each layer for each word
- Whether the model treats similar inputs similarly

### What it CANNOT show (and what you'd need):
- **What each dimension means** — individual dimensions don't have clean meanings. You'd need Sparse Autoencoders (SAEs) to decode the features
- **Why the model makes a specific prediction** — you'd need attribution methods (gradient-based saliency) to trace the output back to specific inputs
- **Whether the model is "right"** — this tool shows the internal process, not whether the result is correct

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                       │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────────────┐  │
│  │   Tab 1   │ │   Tab 2   │ │  Tab 3   │ │    Tab 4      │  │
│  │ Heatmaps  │ │ Geometry  │ │  Flow    │ │  Attention    │  │
│  └─────┬─────┘ └─────┬─────┘ └────┬─────┘ └──────┬────────┘  │
│        │             │            │               │          │
│  ┌─────┴─────────────┴────────────┴───────────────┴───────┐  │
│  │              Visualization Layer (Plotly)               │  │
│  │   heatmaps.py | geometry.py | layer_flow.py | attn.py  │  │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │                                  │
│  ┌────────────────────────┴───────────────────────────────┐  │
│  │              Analysis Layer                             │  │
│  │     dimensionality.py (PCA)  |  similarity.py (cosine) │  │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │                                  │
│  ┌────────────────────────┴───────────────────────────────┐  │
│  │              Extraction Layer                           │  │
│  │          activations.py (hooks into the model)          │  │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │                                  │
│  ┌────────────────────────┴───────────────────────────────┐  │
│  │              Model Backend                              │  │
│  │    TransformerLens (GPT-2 running actual inference)     │  │
│  └────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Running the Dashboard

```bash
cd ~/activation-xray
.venv/bin/streamlit run src/dashboard/app.py
```

Then open **http://localhost:8501** in your browser.

The first load takes ~30 seconds (downloading and loading GPT-2). After that, results are cached and switching between prompts is fast.
