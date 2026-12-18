# Dataset decision • before modeling

Use UNSW-NB15. The prepared flow records support binary detection, nine attack families for recall, and a fixed external test partition. There is no need to change to CICIDS2017. This is a supervised anomaly proxy with laboratory traffic, not open-set detection.

[UNSW source and terms](https://research.unsw.edu.au/projects/unsw-nb15-dataset) specify 175,341 train and 82,332 test. The [public mirror](https://github.com/tichill/UNSW_DATA) reverses these names. Here raw/testing.csv supplies TRAIN and raw/training.csv supplies TEST. Never concatenate and randomly resplit. The downloader verifies both byte hashes and schema. Neither raw data nor any employer material is distributed. Follow UNSW academic-use conditions and cite both papers.

* N. Moustafa and J. Slay (2015), UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set), MilCIS.
* N. Moustafa and J. Slay (2016), The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset, Information Security Journal: A Global Perspective.
