# Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares

[Paper](docs/assets/csi300-study.pdf) · [Research project page](https://e-fei.github.io/csi300-forecast-study/) · [Original account results](examples/five-accounts.csv) · [Forecast error estimates](evidence/paper-20261210-a/price-uncertainty.csv)

This coursework study compares five-day stock price forecasts and executable portfolio rankings on the Shanghai and Shenzhen main-board subset of the CSI 300. Each simulated account starts with CNY 100,000 on 10 October 2025 and ends on 23 October 2026. The registered LightGBM rank portfolio returned −0.33%, 8.49 percentage points above the dividend-inclusive benchmark, with a 9.61% maximum drawdown.

## Explore the release

- Open [docs/index.html](docs/index.html) in a browser after cloning, or visit the hosted page. Use **Compare** to overlay strategies and **Replay** to follow all 252 sessions. Switch between cumulative return, net assets and drawdown. The summary table reports the maximum drawdown over the full period.
- Open [Trade replay](https://e-fei.github.io/csi300-forecast-study/#replay) on the project page or use the [standalone view](docs/replay.html). With LightGBM rank visible under Frozen strategies, the link beneath the performance chart opens the selected date. The replay follows this one simulated account throughout the 252 sessions. **Rebalances only** steps through its 51 scheduled rebalances.
- **Paper example** opens the 14 January 2026 session. Four orders filled and two planned purchases could not be submitted. **Stock P&L** breaks down the daily change after costs. Only the paper’s six example decisions identify securities. Anonymous rows have no persistent identifier across sessions. The full position ledger, quotes and model scores remain local.
- In **What changed the outcome?**, jump to the 30 June 2026 low or switch to exploratory momentum blends. The exploratory view shows five accounts including the momentum control. Its CSV includes all nine accounts.
- [The factor dictionary](evidence/model-20261128-a/factor-dictionary.csv) gives the formulas for all 20 inputs. [The training configuration](configs/master-matrix-v1.json) defines the historical splits, ablations, seeds and ensemble.
- [Original five-day errors](examples/five-day-price.csv) are in CNY per share. The [rank diagnostics](examples/rank-scores.csv) correlate predictions with subsequent open-to-open returns. [Nine exploratory accounts](evidence/master-explore-20261206-e/comparison.csv) use design choices made after observing the formal window.
- [Historical cost and rebalancing tests](evidence/history-sensitivity-20261209-a/comparison.csv) use three separate years. [Corrected blend histories](evidence/blend-history-fix-20261209-a/comparison.csv) document results with the final ranking tree.
- The original analysis uses unadjusted quotes, corporate entitlements, A-share trading restrictions, commissions, taxes and slippage. Raw vendor data, individual forecasts, private transaction ledgers and the student submission are held separately.

## Run the public examples

From the checkout root, use Python 3.12+ for the following examples. Both the synthetic daily-bar tests and the vector figure use the standard library:

```sh
python3 -m unittest discover -s tests -p test_tdx_intake.py -v
python3 -m unittest discover -s tests -p test_trade_replay_page.py -v
python3 scripts/plot_history_sensitivity.py evidence/history-sensitivity-20261209-a returns.svg
python3 -m http.server 8000 --directory docs
```

Open http://localhost:8000 after starting the server. The CSVs in examples/ are aggregate outputs from the frozen runs. The tests construct an artificial binary price record and validate date alignment and unchanged-price forecasts.

## Rebuild the paper

The [selection checks](evidence/paper-20261210-a/selection-diagnostics.csv) use the ten stocks originally ranked highest on each of 50 rebalance dates with a complete holding horizon. The additional index comparison compounds the prior closing equity weight against the next daily index return, with zero interest on cash. These are retrospective diagnostics of the frozen accounts. The diagnostic script requires the original private snapshots.

The following command recreates the editable English manuscript from the displayed table values and released figures. It requires Python 3.12, python-docx 1.2.0, pandas 2.2.3 and Pillow. No vendor data are needed to rebuild this document.

```sh
python3 scripts/build_task2_paper.py docs/assets study.docx --display-tables examples/paper-tables.json --author "Yifei Lu" --repo-url https://github.com/e-fei/csi300-forecast-study --site-url https://e-fei.github.io/csi300-forecast-study/
```

The [watercolor bull and bear](scripts/paper_art/bull-bear.png) were generated with OpenAI ImageGen for the title page. Figure 4 shows the measured portfolios. The abstract has an engraved border, and each footer places a live Word page number in a fictional banknote. All [page ornaments](scripts/paper_art) are included. Run `node scripts/build_paper_art.cjs docs` with sharp 0.35.5 to regenerate the link icons, rules, abstract frames and banknote design. The watercolor is supplied separately. If the abstract changes length, adjust the frame height and recheck the first page after export.

## Full study pipeline

Historical replay requires authorized copies of the snapshots listed in the configurations. Later vendor archives can differ. The scheduled cutoff excludes labels whose outcomes had not yet occurred.

| Stage | Entry points | Input or output |
|---|---|---|
| Market data | scripts/fetch_tdx_intake.py, scripts/run_tdx_intake.py, scripts/fetch_model_history.py | TongdaXin data, calendars, constituents and documented checksums. The fetcher verifies a local snapshot by default. Use --fetch for online acquisition. |
| Factors and targets | scripts/development_panel.py, scripts/train_development.py, scripts/train_cutoff_candidates.py | Historical stock-day inputs, separate price and holding-period targets, and frozen tree weights. |
| MASTER | scripts/master_matrix_fit.py, scripts/master_cutoff_pipeline.py | Local labeled training pack, chronological validation, five seeds and two objectives. Full historical fits used two A800 GPUs. |
| Portfolio | scripts/issue_formal.py, scripts/run_formal_open.py, scripts/run_formal_ledgers.py | Day-by-day signals, orders with prior-close cash reservations, and corporate-action-aware daily assets. |
| Evaluation | scripts/check_qlib_results.py, scripts/paper_selection_checks.py, scripts/run_history_sensitivity.py, scripts/replay_formal_drawdown.py | Qlib metric checks, historical cost stress tests and a drawdown-to-order replay. |
| Interactive replay | scripts/build_trade_replay.py, scripts/build_offline_replay.py | The exporter reconciles each close against the original snapshots and writes a public allowlist of derived fields. The offline builder embeds private details only in a separate local file. |
| Paper figures | scripts/plot_task2_paper.py, scripts/build_task2_paper.py | Read frozen input files to generate figures and editable tables. Author details are supplied at runtime. |

Environment pins for the tree, market-data and CPU deep-learning stages are in configs/development-env-v1.txt, configs/formal-env-v1.txt and configs/master-macos-env-v1.txt. For the independent evaluation use pyqlib==0.9.7, mlflow==2.22.2, numpy==2.2.6 and pandas==2.2.3. The exact private replay also needs dated index membership, price limits, exchange notices and corporate actions in the project snapshot layout. Integration tests that consume these archives require local access to them.

## Sources and licenses

Original research code is under the [MIT License](LICENSE). The adapted [MASTER network](third_party/master/README.md) retains the authors’ MIT notice and pinned revision. LightGBM, PyTorch and Microsoft Qlib are runtime dependencies distributed under their own licenses. Market-data usage and redistribution rights are governed by the original providers.

The project page draws on [Roman Hauksson’s Academic Project Page Template](https://github.com/RomanHauksson/academic-project-astro-template/tree/0e90d4f36bad6ee0af330964bdf0002fe451283d) and [Nerfies](https://nerfies.github.io/). The adapted layout is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The page runs as static HTML, CSS and JavaScript. The animated cover stylizes excerpts from the LightGBM and benchmark series. Use the interactive chart for measured values. The local [Inter](https://github.com/rsms/inter) variable font ships under the [SIL Open Font License](docs/assets/Inter-OFL.txt).

- [LightGBM, Ke et al., NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- [MASTER, Li et al., AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/27767)
- [Qlib, Yang et al., 2020](https://arxiv.org/abs/2009.11189)
