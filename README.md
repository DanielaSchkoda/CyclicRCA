# CyclicRootCauseAnalysis

The scripts ```run_....py``` run the experiments and ```create_plots.ipynb``` creates the plots.

To run the real-world-experiments, some benchmark data has to be downloaded:


| dataset   | obtain from | license | original paper |
|-----------|---------------|---------|---------------|
|   Petshop       |   download [this package](https://github.com/amazon-science/petshop-root-cause-analysis) and save in ```src/external/petshop```.            |     Apache-2.0 (code) and CC-BY-4.0 (dataset)    |          [Hardt, M. et. al. (2024). The PetShop dataset - Finding causes of performance issues across microservices.](https://arxiv.org/abs/2311.04806)     |
|      RCAEval Benchmark     |    Run      download_rcaeval_bencmark.py      |    CC-BY-4.0     |       [Pham, L. et. al. (2024) Root Cause Analysis for Microservice System based on Causal Inference: How Far Are We?](https://dl.acm.org/doi/10.1145/3691620.3695065)         |
|     Gene Expression      |       Run      download_gene_expression_data.py        |    CC-BY-4.0     |        [Yepez, V. A. et. al. (2021) Clinical implementation of RNA sequencing for Mendelian disease diagnostics](https://link.springer.com/article/10.1186/s13073-022-01019-9#citeas)   |