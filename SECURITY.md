# Security

## Model files

embed-head writes a fitted probe as a NumPy `.npz` archive (format `embed-head.probe`, version 1). The archive stores numeric arrays and one JSON object named `meta`. Coefficients, intercepts, scaler statistics, class labels, calibration thresholds, and head settings live there.

`load_model` reads that archive with `numpy.load(..., allow_pickle=False)`. It does not unpickle the file. Paths ending in `.joblib`, `.pkl`, or `.pickle` are refused, including files you produced with an older experiment. A renamed pickle is not a weight file and is rejected.

## Inputs

The command line and `load_embeddings` read local tables you pass in. The package does not download imagery, embeddings, or weights, and it does not send the table to a service.

NumPy inputs are loaded with `allow_pickle=False`. An object array that would require pickle is rejected.

## Reporting a vulnerability

Report security issues through GitHub private vulnerability reporting:

https://github.com/Priahi/embed-head/security
