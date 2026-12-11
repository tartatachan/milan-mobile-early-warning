# Data

Telecom Italia, *Telecommunications – SMS, Call, Internet – MI*, Harvard Dataverse, version 1.3. The derived activity panels are available under the Open Database License 1.0. [from BigDataChallenge contest](https://theodi.fbk.eu/openbigdata/) · [Dataset record](https://doi.org/10.7910/DVN/EGZHFV) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

Each daily input is checked against the publisher’s byte count and MD5. The reducer sums nonmissing Internet activity (column 8) across country codes for each grid square and ten-minute bin. An observed zero stays zero. An absent or all-null measurement stays missing. The nine predefined 5 × 5 patches contain 225 cells. The measurements are activity indices; service capacity and congestion labels are unavailable. [Daily source identifiers and checksums](research/data/source_metadata.json) · [Reducer](research/prepare_data.py)

The MIT license in this repository covers original code. Data attribution and database terms apply separately to the extracts.
