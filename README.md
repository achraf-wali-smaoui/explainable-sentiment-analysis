# Explainable sentiment analysis

A small binary multinomial naive Bayes classifier with additive token-level log-odds explanations and temperature scaling. An optional pretrained transformer interface provides batched inference and word-deletion sensitivity. The synthetic sample does not establish sentiment accuracy or calibration.

```text
labelled documents → token counts → log-odds contributions → probability
```

Install with `python -m pip install .`, run `python examples/demo.py`, and test with `python -m unittest discover -s tests`. Fit temperature only using held-out calibration data; a chosen temperature is not a calibration guarantee. Unknown words are ignored.

Reference: [Guo et al., calibration of modern neural networks](https://arxiv.org/abs/1706.04599).

Install optional inference dependencies with `python -m pip install ".[transformer]"`. Run `python examples/local_transformer.py` to exercise batching, checkpoint loading and deletion on a tiny randomly initialized BERT generated locally. This checks execution, not accuracy. Instantiate `TransformerClassifier(model_id, revision)` with a trusted model and a pinned commit revision for real inference. Only safetensors weights are loaded. Model files must be acquired separately under their own license. Deletion sensitivity is not a causal explanation and may reflect tokenization artifacts.
