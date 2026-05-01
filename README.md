# Reversible Semantic Anchor (RSA)

RSA is an experimental framework for preserving semantic intent across multi-agent handoffs using a compressed latent anchor instead of raw text-only transfer.

## Quick Start

1. Create and activate a Python virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run the end-to-end demo:
   - `python main.py`
4. Run research experiments:
   - `python experiments/rsa_experiments.py`
5. Run the training/test/stress flows (separately):
   - Train (real optimization loop): `python train_data.py`
   - Test (PAWS drift + Precision/Recall, requires a trained checkpoint): `python test_data.py --checkpoint checkpoints/rsa_latest.pt`
   - Stress test (agent-data chain, requires a trained checkpoint): `python stress_test.py --checkpoint checkpoints/rsa_latest.pt`
6. Generate visualizations:
   - `python visualization/plot_rsa_results.py`

Generated charts are saved in `visualization/`.

## Methodology

### Core Idea

Instead of passing only natural language between Agent A and Agent B, RSA inserts a reversible latent channel:

- Agent A output -> RSA Encoder -> Semantic Anchor -> RSA Decoder -> Agent B input

This allows testing whether a compact latent representation preserves intent better than text summaries under the same byte budget.

### 6-layer Transformer Encoder Architecture

The encoder (`models/encoder.py`) uses a **6-layer Transformer Encoder** with:

- Input shape `(B, S, d_model)` where `d_model` is typically the latent bottleneck space.
- A learnable `[CLS]` token prepended to each sequence.
- Learnable positional embeddings for `S + 1` tokens.
- Pre-LN Transformer blocks (`norm_first=True`) for training stability.
- GELU activation and multi-head self-attention (`nhead` configurable).

After the 6-layer stack, the `[CLS]` output vector is extracted as the **semantic anchor** `(B, d_model)`.

### Decoder and Reversibility

The decoder (`models/decoder.py`) is an MLP:

- `latent_dim -> 512 -> 256 -> output_dim(768)`

It reconstructs a semantic representation from the anchor. Reversibility quality is evaluated with:

- cosine-based intent similarity
- reconstruction loss (MSE)
- drift metrics across multi-step handoffs
- advanced text metrics (BERTScore, LLM-as-a-Judge, token efficiency ratio)

## Configuration

All experiment hyperparameters are centralized in `config.yaml`:

- training hyperparameters (`learning_rate`, `epochs`, `batch_size`)
- model dimensions (`latent_dim`, `token_dim`, `max_seq_len`)
- agent names and transfer settings
- experiment controls for noise, bottleneck sizes, and transfer pairs

Use `config.yaml` to change runs without editing source code.

## Dataset Links

This project currently uses the following Hugging Face datasets:

- Alpaca: [https://huggingface.co/datasets/tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)
- Agent Data: [https://huggingface.co/datasets/arcee-ai/agent-data](https://huggingface.co/datasets/arcee-ai/agent-data)
- PAWS (Kaggle): [https://www.kaggle.com/datasets/thedevastator/the-paws-dataset-for-paraphrase-identification?resource=download](https://www.kaggle.com/datasets/thedevastator/the-paws-dataset-for-paraphrase-identification?resource=download)
