# MASTER network core (MIT)

Copyright (c) 2025 Data Management Technology and AI. See [LICENSE](LICENSE).
Upstream: [MASTER](https://github.com/SJTU-DMTai/MASTER/tree/de8f58557096abde4216a701b35fc4368158d111),
Li et al., [MASTER: Market-Guided Stock Transformer for Stock Price Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/27767), AAAI 2024.

`master_core.py` is `master.py` at that revision, omitting just the `base_model.SequenceModel` import and everything from the `MASTERModel(SequenceModel)` training wrapper onward. Upstream file SHA-256: `e5e798952c9636c8c43fc91cff51a6dbbebc009b99d16a1ae090be32d0744fe4`. The market gate, time attention, cross-stock attention, temporal pooling and scalar decoder are unchanged. No upstream data, pickles, training wrappers or weights are used. Our separate date loader, normalization, loss masks, two target fits and historical tests are in `scripts/`. D40 is a narrower CPU acceptance run, not a replication of the paper's reported performance.
