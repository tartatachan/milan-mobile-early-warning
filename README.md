# Milan mobile activity early warning

Can activity in nearby cells help predict a local peak **20–50 minutes in advance**? We test this on 61 days of ten-minute Internet activity from Milan. [Telecom Italia Big Data Challenge](https://theodi.fbk.eu/openbigdata/) · [Data and license](DATA_LICENSE.md)

**Method.** Across 24 target cells, we compare neighboring cells with distant cells matched on their activity levels, variability and daily patterns. Both models see the same local history and regional activity. A second experiment holds the inputs and temporal convolutional network (TCN) fixed and changes the training target from a binary warning to the time of the first crossing.

**Implementation.** At the close of each ten-minute interval, the streaming code reads 225 grid observations, updates the features and scores the 24 targets. Each alert takes one of 12 daily slots. A slot is refunded when a hit is confirmed after six intervals. The feedback controller uses only settled outcomes. [Run the experiments](REPRODUCE.md) · [Streaming replay and timing](reports/stream_latency.json)

**Findings.** Across three preholiday weeks, substituting neighbors for matched distant cells gave the tree model a log-loss gain of −0.49 bits per 1,000 windows (95% interval −1.18 to +0.17). The clearer gain came from the training target. In the same near-neighbor TCN, predicting first-crossing time raised average precision from **0.1361 to 0.1526** (paired gain +0.0165, 95% interval +0.0066 to +0.0246). Early hits rose from 49 to 58, with 36 additional false alarms. In the eight-day Christmas stress test, switching from a fixed threshold to feedback raised early hits from **4 to 6 of 83** and false alarms from **18 to 64**. [Experiment note](reports/experiment_note.md) · [Results and intervals](reports/ablation.csv)

To inspect the scores and thresholds before two recorded peaks, run:

```sh
python3 scripts/demo.py
```
