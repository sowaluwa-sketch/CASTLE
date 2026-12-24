# CASTLE

Official implementation of **The Tell-Tale Traffic: A Causally Regularized State Space Model for LLM-Driven Social Bot Detection**, accepted at IEEE INFOCOM 2027.

The CASTLE source code and preprocessing pipeline are publicly available in this repository.

## Repository layout

```text
code/
  castle.py                 command-line interface
  model/                    model, descriptors, training, and inference
  preprocessing/            session discovery, splitting, windows, and encoding
configs/
  default.toml              default experiment configuration
script/
  run_seeds.py              sequential multi-seed runner
  validate_outputs.py       output validator
social_agent_prompt.md      normal and perturbed collection prompt templates
tests/                      core implementation and protocol tests
```

## Method

Traffic is divided into 30-second windows with a 10-second stride. Within each
encoder window, only LLM- and OSN-related flows are retained, kept as distinct
events, and merged in chronological order. Encoder sequences are therefore
variable length; events in the same second are not aggregated. Windows without
mapped events use a learned null token.

A trailing 60-second context, divided into 60 one-second intervals, is used to
compute temporal, structural, and information-flow descriptors. The one-second
aggregation applies only to this causal context. Sessions are separated after
60 seconds of inactivity or 300 seconds of elapsed time, and session groups are
split at a 7:1:2 ratio before window extraction.

The encoder contains four 128-dimensional Mamba blocks. Representation
learning uses three auxiliary descriptors:

- four GCT values at lags 1, 2, 5, and 10;
- one SCM value estimated with 100 depth-3 gradient-boosted trees and
  five-fold session-grouped cross-fitting;
- one TE value estimated with length-3 histories, five nearest neighbors, and
  20 circular-shift surrogates.

Classification windows are weighted by the inverse number of windows in their
session. Window probabilities are averaged before session-level decisions and
metric calculation. Zero-shot scoring uses one L2-regularized logistic head
per predicted descriptor. Few-shot evaluation freezes the encoder and trains a
linear probe on disjoint calibration sessions.

## Data preparation

Training on the paper's datasets requires the controlled traffic files and the
matching session grouping manifest. The default configuration uses D1 and
expects CSV files under `data/raw/B1/` and `data/raw/H1/`, with a separate
`data/grouping.csv`. The other controlled pools are B2, B3, and H2.

CASTLE uses the following metadata fields:

```text
id,time,domain,up_bytes,down_bytes,label
```

`id` is a pseudonymized source identifier. The code uses it to construct
sessions and maps each resulting session to the internal `terminal_id` field.
The two byte fields record upstream and downstream volume, and `label` denotes
bot or human traffic.

The grouping manifest uses the following columns:

```text
session_id,terminal,operator,execution_run,session,collection_day
```

Related sessions must remain in the same partition.

## Prompt Templates

`social_agent_prompt.md` provides the normal and perturbed prompts used for
data collection. The robustness tests vary timing and payload padding while
keeping the social task and its label unchanged.

## Environment

The training environment uses Linux, Python 3.10+, PyTorch 2.x, CUDA 12.x, and
an NVIDIA GPU. The Mamba encoder requires a compatible `mamba-ssm` build.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
pytest -q
```

CPU-only core tests can use `requirements-dev.txt`.

## Usage

Validate the configuration without accessing traffic data:

```bash
python code/castle.py validate-config --config configs/default.toml
```

After obtaining the data and grouping manifest, prepare the data and train CASTLE:

```bash
python code/castle.py prepare --config configs/default.toml
python code/castle.py train --config configs/default.toml
```

Processed data uses the `flow_events_v2` representation. Fixed-bin NPZ files
and checkpoints produced by earlier revisions are incompatible; rerun
preparation and training after updating the code.

Score the test split and profile batch-one inference:

```bash
python code/castle.py score --config configs/default.toml --split test
python code/castle.py profile --config configs/default.toml --split test
```

Display the few-shot probe arguments:

```bash
python code/castle.py probe --help
```

Run all configured seeds and validate an output directory:

```bash
python script/run_seeds.py --config configs/default.toml --output-root runs/seeds
python script/validate_outputs.py runs/main
```

## Dataset access

The controlled traffic dataset is undergoing final privacy and ethics checks before release.

Access to the controlled dataset is limited to academic research. You can submit an advance
[access request via Google Forms](https://docs.google.com/forms/d/e/1FAIpQLScoWtMvqVPGZk2CCBnD2cAimEUm4fbKD4Aoqt08amR4J4D76Q/viewform).
We will process approved requests once the final privacy and ethics checks are complete.
