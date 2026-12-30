# Transformer from Scratch

**How does “I see a red cat” become “tôi thấy một con mèo đỏ”?** In English the color comes first. In Vietnamese the animal comes first. Follow that change in word order from the first token ID to the final decoder prediction.

This project builds a small encoder–decoder Transformer in 12 runnable notebooks. Start with the [attention calculation](src/numpy_attention.py) if you know matrix multiplication, or revisit [forward and backward propagation](https://github.com/jethzgg/forward-and-backward-propagation-from-scratch) for the chain rule.

![Average decoder cross-attention for the held-out sentence you see a blue cat](assets/cross-attention.png)

The final decoder layer gives *xanh* its largest average attention weight on *blue*. Read across a row to see which source tokens contributed to that step. The map averages four heads and only shows one layer.

## Run it on CPU

Use Python 3.13. On macOS the pinned [PyTorch 2.16.0 wheel](https://pypi.org/project/torch/2.16.0/#files) for standard CPython 3.13 requires Apple Silicon and macOS 14 or later. The reference run used macOS on Apple Silicon. Linux and Windows have not been tested here.

From the repository root on macOS or Linux, create an isolated environment and start the demo.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m src.training
python -m jupyterlab
```

On Windows, use `py -3.13 -m venv .venv` followed by `.venv\Scripts\Activate.ps1` in PowerShell. The notebooks generate the data locally. No GPU, external corpus or pretrained weights are needed. For the notebooks alone, install `requirements.txt`.

## Rebuild one block at a time

Each notebook starts with a question and ends with an exercise. Try the example, hide the implementation, then write your own version of the named function. Leave the tests unchanged so you can use them as a check. Each notebook runs independently.

| Lesson | What to rebuild | Check |
| --- | --- | --- |
| [01 · Tokenization](notebooks/01_Tokenization.ipynb) | [Vocabulary and padding](src/data.py) | [Round trips and split](tests/test_data.py) |
| [02 · Input embedding](notebooks/02_Input_Embedding.ipynb) | [Scaled embedding lookup](src/embedding.py) | [Scale and position](tests/test_layers.py) |
| [03 · Positional encoding](notebooks/03_Positional_Encoding.ipynb) | [Sine and cosine channels](src/embedding.py) | [Position zero](tests/test_layers.py) |
| [04 · Scaled dot-product attention](notebooks/04_Scaled_Dot_Product_Attention.ipynb) | [One NumPy head](src/numpy_attention.py) | [Masked probabilities](tests/test_attention.py) |
| [04b · Attention backpropagation](notebooks/04b_Attention_Backpropagation.ipynb) | [Gradients for Q, K and V](src/numpy_attention.py) | [Autograd and finite differences](tests/test_attention.py) |
| [05 · Multi-head attention](notebooks/05_Multi_Head_Attention.ipynb) | [Split, mix and join heads](src/attention.py) | [Identity projections](tests/test_attention.py) |
| [06 · Feed-forward network](notebooks/06_Feed_Forward_Network.ipynb) | [Position-wise MLP](src/layers.py) | [Single-token perturbation](tests/test_layers.py) |
| [07 · Layer normalization](notebooks/07_Layer_Normalization.ipynb) | [Mean, variance and affine map](src/layers.py) | [Constant features](tests/test_layers.py) |
| [08 · Encoder](notebooks/08_Encoder.ipynb) | [Residual paths and self-attention](src/encoder.py) | [Source padding](tests/test_transformer.py) |
| [09 · Decoder](notebooks/09_Decoder.ipynb) | [Causal and cross-attention](src/decoder.py) | [Future-token isolation](tests/test_transformer.py) |
| [10 · Transformer](notebooks/10_Transformer.ipynb) | [Full encoder–decoder stack](src/transformer.py) | [Logits and gradients](tests/test_transformer.py) |
| [11 · Training and inference](notebooks/11_Training_and_Inference.ipynb) | [Teacher forcing and greedy decoding](src/training.py) | [Memorize four sentences](tests/test_training.py) |

For example, after rewriting the NumPy backward pass, run this test before moving on.

```bash
python -m pytest tests/test_attention.py -k gradients
```

## Inside the model

```text
English IDs  →  embedding + position  →  2 encoder layers  →  source memory
                                                                    ↓
Vietnamese prefix  →  embedding + position  →  2 decoder layers with cross-attention
                                                      ↓
                                           logits for the next token
```

The model uses 32 features per token, 4 attention heads of width 8 and a feed-forward width of 64. Normalization follows each residual addition. Source and target have separate vocabularies. Dropout is zero in this demonstration.

The NumPy example differentiates one attention head by hand. The PyTorch model uses tensor operations, linear projections, embedding tables, dropout and autograd. The attention calculation, masks, normalization, encoder, decoder and decoding loop live in this repository.

$$
P = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right),\qquad O = PV
$$

In the equation, visible keys add zero and hidden keys add negative infinity. In code, `True` means visible. An entirely masked row returns zero weights. For cross-attention the probability tensor has shape `[batch, heads, target length, source length]`.

## Translation experiment

The [generator](src/data.py) combines four subjects, three verbs, four colors and four animals. It assigns 160 unique sentences to training and 32 to a fixed holdout. Every word in the holdout already appears in training. The experiment measures how well the model recombines words in this grammar. It cannot establish general English–Vietnamese translation quality.

Training uses seed 42, Adam, a learning rate of 0.003, batches of 16 and 30 epochs. Training loss averages cross-entropy over non-padding labels. Evaluation generates from BOS, stops at EOS or 16 steps, and requires a complete sequence match.

### Reference run

On an Apple Silicon CPU with Python 3.13.18 and PyTorch 2.16.0, the mean training loss fell from **2.41162** in epoch 1 to **0.00350** in epoch 30. Greedy decoding matched **32 of 32** held-out sentences exactly in this run. Results can vary with the platform.

| Held-out input | Generated output |
| --- | --- |
| you see a blue cat | bạn thấy một con mèo xanh |
| we see a blue dog | chúng tôi thấy một con chó xanh |

## Check the project

```bash
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=80
black --check src tests
isort --check-only src tests
ruff check src tests
bandit -r src
```

The full test run starts a fresh Python kernel for each lesson. Use `python -m pytest --ignore=tests/test_notebooks.py` for a quicker check of the model and training code.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) by Vaswani et al. introduces the encoder–decoder architecture. This small exercise uses a different dataset, model size and training schedule.
- [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer) offers another walkthrough of the architecture.
