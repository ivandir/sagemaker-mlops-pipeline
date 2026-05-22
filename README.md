# sagemaker-mlops-pipeline

A working, end-to-end **SageMaker MLOps pipeline** template, with the surrounding infrastructure defined in **AWS CDK**. SageMaker has all the primitives for a real MLOps loop, but wiring them into something that runs takes longer than it should. This repo is the working starting point.

The pipeline encodes the path a model takes from raw data to the Model Registry, with a quality gate in the middle so a bad model can't get promoted:

```
Preprocess  →  Train  →  Evaluate  →  CheckAccuracy ──(pass)──►  RegisterModel
                                          │
                                          └──(fail)──►  stop, nothing registered
```

## What's in the box

| Piece | File | What it does |
| --- | --- | --- |
| Pipeline DAG | `src/sagemaker_mlops/pipeline.py` | The four-step SageMaker Pipeline, built with the SageMaker SDK |
| Config | `src/sagemaker_mlops/config.py` | One dataclass for every knob: compute, spot, the accuracy gate |
| Infrastructure | `src/sagemaker_mlops/infra_stack.py` | CDK stack: artifacts bucket, execution role, Model Package Group |
| Step scripts | `scripts/` | `preprocessing.py`, `train.py`, `evaluate.py` — run inside the containers |
| Example | `examples/run_pipeline.py` | Deploys the pipeline against your account |

## The quality gate is the point

Most "MLOps pipeline" examples stop at training. The interesting part is what happens after: deciding whether a freshly trained model is good enough to register. This pipeline computes accuracy on a held-out test split, writes it to `evaluation.json`, and a `ConditionStep` reads `metrics.accuracy.value` with `JsonGet` and compares it against the `MinAccuracy` parameter. Clear the bar and the model is registered to the Model Registry as `PendingManualApproval`. Miss it and the pipeline stops, registering nothing. A bad training run can't be promoted by accident.

## Quick start

### 1. Deploy the infrastructure

```bash
pip install -e ".[dev]"
cdk deploy        # creates the bucket, execution role, and model package group
```

Note the stack outputs: `ArtifactsBucketName`, `ExecutionRoleArn`, `ModelPackageGroupName`.

### 2. Upload some data

Drop a CSV (label in the last column) at `s3://<bucket>/mlops-demo/input/data.csv`. Any tabular classification dataset works; the scripts are generic.

### 3. Create and run the pipeline

```bash
python examples/run_pipeline.py \
    --role-arn  <ExecutionRoleArn> \
    --bucket    <ArtifactsBucketName> \
    --start
```

Without `--start` it only upserts the pipeline definition so you can inspect the DAG in SageMaker Studio before running it.

## Configuration

Everything lives in `PipelineConfig`:

```python
from sagemaker_mlops.config import PipelineConfig

config = PipelineConfig(
    role_arn="arn:aws:iam::...:role/...",
    bucket="my-artifacts-bucket",
    min_accuracy=0.85,          # the gate
    use_spot_training=True,     # managed spot, ~70% cheaper training
    training_instance_type="ml.m5.xlarge",
)
```

### Managed spot training

`use_spot_training=True` (the default) runs the training job on spot capacity with a checkpointing-friendly `max_wait`. For most training jobs this cuts the bill substantially in exchange for possible interruption. Set it to `False` for latency-sensitive runs.

## What's implemented vs. on the roadmap

This first cut covers the core loop end-to-end. Two pieces from the broader MLOps story are intentionally left as documented extension points rather than half-built:

| Capability | Status |
| --- | --- |
| Preprocess → Train → Evaluate → gate → Register | Implemented |
| Managed spot training | Implemented |
| Model Registry integration | Implemented |
| A/B endpoint deployment with traffic shifting | Roadmap — register-then-deploy is a separate concern from the training pipeline; the registered model package is the handoff point |
| CloudWatch Model Monitor (data/quality drift) | Roadmap — attaches to the deployed endpoint, downstream of registration |

The honest reason: deployment and monitoring hang off the *endpoint*, not the training pipeline. Bolting them onto this DAG would conflate two lifecycles. The Model Registry is the clean seam between "we trained a good model" and "we serve it."

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests run with no AWS account. The CDK tests synthesize the stack and assert on the template. The pipeline tests build the DAG object and introspect its steps, parameters, and the spot-training flags. They deliberately don't call `pipeline.definition()` or `upsert()`, because those reach out to AWS — construction alone is offline, which is what makes the DAG unit-testable.

## A note on what's verified

The test suite proves the CDK template is correct and the pipeline DAG is wired the way it should be. It does **not** prove a live run succeeds end-to-end on SageMaker. Validating an actual execution against a real account, including the container scripts running in the managed environment, is the next step before treating this as battle-tested rather than a well-formed template.

## Requirements

- Python ≥ 3.9
- An AWS account with SageMaker access (for real runs)
- `sagemaker` ≥ 2.200, `aws-cdk-lib` ≥ 2.140

## License

MIT © Ivandir Ndrio
