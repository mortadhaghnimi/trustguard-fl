# Dataset

This study uses the public UNSW-NB15 flow records for binary classification. Attack-family labels are used to construct simulated client partitions and report per-family recall.

The [UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) lists 175,341 training and 82,332 test records for the prepared split. The [mirror](https://github.com/tichill/UNSW_DATA) names the files in reverse. The preparation script maps the larger file to training and the smaller file to testing, and verifies their SHA-256 hashes.

Raw records are downloaded by `python -m scripts.prepare` and are not distributed in this repository. Follow the dataset's terms of use. The overlap filtering procedure is described in [the experiment protocol](../EXPERIMENT_PROTOCOL.md).

## References

- N. Moustafa and J. Slay, “UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set),” MilCIS, 2015.
- N. Moustafa and J. Slay, “The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset,” Information Security Journal, 2016.
