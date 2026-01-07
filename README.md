# Neural Machine Translation: English to Urdu

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-EE4C2C.svg)](https://pytorch.org/)

A comprehensive implementation and comparative analysis of neural machine translation (NMT) models for English-to-Urdu translation. This project implements and evaluates four different neural architectures: RNN, LSTM, GRU, and Transformer-based models using a large-scale parallel corpus.


## 🎯 Overview

This project tackles the challenging task of neural machine translation between English and Urdu— a morphologically rich and script-diverse language pair. The implementation includes:

- **Complete NLP Pipeline**: Data preprocessing, tokenization, vocabulary building, and embedding integration
- **Four Model Architectures**: RNN, LSTM, GRU, and Transformer-based encoder-decoder models
- **Pretrained Embeddings**: FastText word embeddings (300D) aligned with custom vocabularies
- **Comprehensive Evaluation**: 5 evaluation metrics (BLEU, CHRF, METEOR, Perplexity, BERTScore)
- **Production-Ready Code**: Optimized training loops, memory-efficient data loading, and modular architecture

## ✨ Key Features

- 🔄 **Advanced Data Pipeline**
  - Large-scale dataset handling (1.3M+ sentence pairs)
  - Intelligent text cleaning and preprocessing
  - Language-specific normalization for English and Urdu
  - Deduplication and quality filtering

- 🧠 **Multiple Model Architectures**
  - Basic RNN Encoder-Decoder
  - LSTM with forget gates and cell states
  - GRU with gated recurrent units
  - Transformer with multi-head self-attention

- 📊 **Robust Evaluation Framework**
  - BLEU Score: Standard machine translation metric
  - CHRF Score: Character-level fluency metric
  - METEOR: Semantic similarity with paraphrasing
  - Perplexity: Language model quality assessment
  - BERTScore: Contextual semantic similarity

- ⚡ **Optimizations**
  - Teacher forcing with configurable ratio (70%)
  - Gradient clipping to prevent exploding gradients
  - Memory-efficient batch processing with pin_memory
  - Reproducible results with fixed random seeds

## 📊 Dataset

### Source
**CCAligned English-Urdu Parallel Corpus**
- Website: [OPUS - CCAligned v1](http://opus.nlpl.eu/CCAligned.php?lang=en-ur)
- Release: v1 (February 2021)
- Original pairs: 1,371,930 sentences

### Dataset Statistics
| Metric | Value |
|--------|-------|
| Total Sentence Pairs | 120,000 |
| Cleaned Pairs | 107,682 |
| English Vocabulary | 62,541 tokens |
| Urdu Vocabulary | 55,089 tokens |
| Avg English Length | 11.43 tokens |
| Avg Urdu Length | 13.02 tokens |
| Train/Val/Test Split | 80% / 10% / 10% |
| Max Sequence Length | 60 tokens |
| Embedding Dimension | 300 (FastText) |

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- CUDA 11.0+ (optional, for GPU acceleration)
- 16GB+ RAM (recommended for full dataset)

### Setup

**Install dependencies**
```bash
pip install -r requirements.txt
```

### Required Packages
```
torch>=1.9.0
numpy>=1.19.0
pandas>=1.1.0
gensim>=4.0.0
sacrebleu>=2.0.0
bert-score>=0.3.0
nltk>=3.6.0
scikit-learn>=0.24.0
matplotlib>=3.3.0
tqdm>=4.50.0
```


### Key Configuration Parameters

Edit the config dictionaries in the main script:

```python
# Data preprocessing config
CONFIG = {
    "remove_digits": True,
    "remove_urdu_latin_words": True,
    "min_tokens": 1,
    "max_tokens": 80,
}

# Training config
RNN_CONFIG = {
    "embedding_dim": 300,
    "hidden_size": 256,
    "num_layers": 1,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "epochs": 3,
    "teacher_forcing_ratio": 0.7,
}

# Transformer config
TRANSFORMER_CONFIG = {
    "d_model": 256,
    "nhead": 4,
    "num_encoder_layers": 2,
    "num_decoder_layers": 2,
    "dim_feedforward": 512,
    "dropout": 0.1,
}
```

## 🧠 Models

### Architecture Overview

#### 1. **Basic RNN Encoder-Decoder**
- **Structure**: Simple RNN with GRU cells
- **Hidden Units**: 256
- **Layers**: 1
- **Parameters**: ~2.5M
- **Best For**: Quick prototyping, baseline comparisons

#### 2. **LSTM Encoder-Decoder**
- **Structure**: LSTM with forget gates and cell state
- **Hidden Units**: 256
- **Layers**: 1
- **Parameters**: ~3.2M
- **Best For**: Capturing long-term dependencies
- **Performance**: Highest CHRF (8.55) and BERTScore (0.8269)

#### 3. **GRU Encoder-Decoder**
- **Structure**: GRU with reset and update gates
- **Hidden Units**: 256
- **Layers**: 1
- **Parameters**: ~2.8M
- **Best For**: Balanced speed and accuracy
- **Performance**: Second-best overall (CHRF: 6.58)

#### 4. **Transformer (Attention-Based)**
- **Structure**: Multi-head self-attention architecture
- **Model Dimension**: 256
- **Attention Heads**: 4
- **Encoder/Decoder Layers**: 2 each
- **Feed Forward Dimension**: 512
- **Parameters**: ~4.1M
- **Best For**: Parallel processing, capturing global dependencies

### Technical Details

All models implement:
- **Encoder-Decoder Architecture**: Processes source sequence → generates target sequence
- **Teacher Forcing**: 70% of the time uses ground truth as input during training
- **Pretrained Embeddings**: FastText (300D) initialized from pretrained vectors
- **Attention Mechanism** (Transformer only): Self-attention and cross-attention layers
- **Padding & Masking**: Proper handling of variable-length sequences

## 📊 Results

### Performance Comparison

| Model | CHRF | Perplexity | BERTScore | Params | Train Time |
|-------|------|------- ----|------------|-----------|--------|
| **RNN** | 1.52 | 1.06 | 0.0712 | 2.5M | ~10 min |
| **LSTM** | 8.55 | 1.68 | 0.8269 | 3.2M | ~10.5 min |
| **GRU** | 6.58 | 1.68 | 0.8121 | 2.8M | ~10.4 min |
| **Transformer** | 0.0000 | 1.72 | 0.7659 | 4.1M | ~11.8 min |

### Training Curves

**Validation Loss Over Epochs:**
- RNN: 1.5166 → 1.2035 → 1.0768
- LSTM: 1.5915 → 1.3260 → 1.2396
- GRU: 1.5192 → 1.2090 → 1.0823
- Transformer: 1.7588 → 1.6472 → 1.6060

### Key Findings

🥇 **Best Overall Performance**: LSTM
- Highest CHRF score (8.55) indicating strong character-level fluency
- Best BERTScore (0.8269) for semantic similarity
- Effective handling of long-term dependencies

🏃 **Fastest Training**: RNN (~10 minutes)
- Simplest architecture with fewest parameters
- Suitable for real-time applications

⚖️ **Best Balance**: GRU
- Similar performance to LSTM with fewer parameters
- More efficient training than LSTM
- Good trade-off between speed and accuracy

### Evaluation Metrics Explained

- **CHRF Score**: Character-level F-score for fluency assessment (0-100, higher is better)
- **Perplexity**: Measures language model quality (lower is better, 1 = perfect)
- **BERTScore**: Contextual similarity using BERT embeddings (0-1, higher is better)

## 🔍 Detailed Analysis

### Model Strengths & Weaknesses

| Model | Strengths | Weaknesses |
|-------|-----------|-----------|
| **RNN** | Fast training, simple architecture | Limited context window, vanishing gradients |
| **LSTM** | Best performance, captures long dependencies | Higher computational cost, more parameters |
| **GRU** | Efficient, good balance of speed/accuracy | Slightly worse than LSTM in some metrics |
| **Transformer** | Attention mechanism, parallel processing | Slower training, requires more data |

### Why LSTM Won

1. **Gating Mechanism**: Forget and input gates effectively control information flow
2. **Cell State**: Maintains long-term dependencies through separate memory cell
3. **Optimization**: Adam optimizer with good learning rate convergence
4. **Embedding Quality**: FastText embeddings provide rich semantic representations

## 🛠️ Technical Implementation

### Data Preprocessing Pipeline

1. **Unicode Normalization**: NFKC normalization for consistency
2. **Text Cleaning**: 
   - Punctuation removal
   - Digit handling
   - Language-specific cleaning (lowercase for English, Urdu character normalization)
3. **Tokenization**: Word-level with special tokens `<pad>`, `<unk>`, `<sos>`, `<eos>`
4. **Vocabulary Limiting**: Top 75,000 tokens per language
5. **Padding**: Fixed sequence length of 60 tokens
6. **Train/Val/Test Split**: 80%/10%/10% stratified split


## 🎓 Educational Value

This project demonstrates:
- Complete NLP pipeline from data to model deployment
- Practical implementation of 4 different neural architectures
- Handling of large-scale datasets with memory efficiency
- Comprehensive evaluation of translation models
- Best practices in deep learning (reproducibility, validation, metrics)

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ✍️ Author

Muhammad Adeel 

---

