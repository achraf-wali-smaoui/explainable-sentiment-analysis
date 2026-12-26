# Explainable sentiment analysis

See which words drive a binary sentiment prediction with multinomial naive Bayes. The explanation adds each known token's log-odds contribution to the prior. The optional transformer path measures something different: how much a selected label's probability drops when one word is removed.

```text
labelled documents → token counts → log-odds contributions → probability
```

With Python 3.10 or newer:

```sh
python -m pip install .
python examples/demo.py
python -m unittest discover -s tests
```

The four-document example returns a positive-class probability of 0.8571 for “good helpful delivery”. “Delivery” contributes zero log-odds because it occurs equally often in both classes. This checks the explanation arithmetic, not sentiment accuracy. The bag-of-words model ignores unknown words and does not model word order or negation. Temperature scaling takes a supplied temperature; fit that value on separate calibration data if calibrated scores matter.

Reference: [Guo et al., calibration of modern neural networks](https://arxiv.org/abs/1706.04599).

Install the transformer extra with `python -m pip install ".[transformer]"`, then run `python examples/local_transformer.py`. It loads a tiny, locally generated BERT checkpoint and verifies that a two-text batch and a two-word deletion example return the expected output shapes. Random weights make it an execution check only.

For real inference, pass a trusted model ID and pinned revision to `TransformerClassifier`. The loader requires safetensors weights and leaves remote code disabled. Model files are acquired separately under their own license. Deletion scores are sensitive to tokenization and truncation; they are not causal explanations.
