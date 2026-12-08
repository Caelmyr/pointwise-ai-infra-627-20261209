# KilnTrain

KilnTrain replays supervised furnace calibration shifts from JSON Lines. Process readings and maintenance readings can arrive with different weights or no label. A committed update advances a shared calibration model. Point checks report the active model version and the decision for the reading sent by the caller.

## Run

Requires Python 3.11 and the standard library. Run from the checkout root.

```sh
python3 -m kilntrain run --parcel-rows 0 < sample_data/divergence.ndjson
python3 -m kilntrain run --parcel-rows 1 < sample_data/split-labels.ndjson
python3 -m unittest discover -v
```

`--parcel-rows N` controls how many observations travel in a parcel. `0` keeps each explicit step together. A short final parcel belongs to the current step. A run accepts successive sessions through the same standard input stream and emits receipts to standard output. Invalid records stop the replay with status `2` and one diagnostic on standard error. The wire contract is in [the protocol specification](docs/SPEC.md).

## Compare receipts

```sh
python3 -m kilntrain run --parcel-rows 0 < sample_data/divergence.ndjson > whole.ndjson
python3 -m kilntrain run --parcel-rows 1 < sample_data/divergence.ndjson > parcels.ndjson
python3 -m kilntrain audit whole.ndjson parcels.ndjson
```

`audit` compares receipt fields in order, omits the physical `parcels` count, and applies `--atol` to numeric readings. Exit `0` indicates a match, `1` a difference, and `2` a read error. `checked` is the number of consecutive matching receipts.

## Long shift and container

```sh
python3 -m kilntrain generate --rows 600000 | python3 -m kilntrain run --parcel-rows 17
```

The generator writes one three-feature session with repeating weighted and missing-label observations. The generated event count includes the requested number of rows and four control events.

```sh
docker build -t kilntrain:local .
docker run --rm --network none -i kilntrain:local run --parcel-rows 0 < sample_data/divergence.ndjson
docker run --rm --network none --entrypoint python3 kilntrain:local -m unittest discover -v
```
