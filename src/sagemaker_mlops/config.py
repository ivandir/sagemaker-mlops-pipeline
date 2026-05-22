"""Configuration for the MLOps pipeline.

Everything the pipeline needs to know is in one dataclass so a pipeline can be
described in a single object and version-controlled. Defaults are sensible for
a small tabular-classification demo; override them for real work.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PipelineConfig:
    # --- Identity ---------------------------------------------------------
    pipeline_name: str = "mlops-demo-pipeline"
    model_package_group_name: str = "mlops-demo-models"
    region: str = "us-east-1"

    # --- Required at deploy time -----------------------------------------
    # The SageMaker execution role and artifacts bucket created by the CDK
    # stack (see infra_stack.py). Tests pass dummy values; real runs pass the
    # CloudFormation outputs.
    role_arn: str = "arn:aws:iam::000000000000:role/SagemakerExecutionRole"
    bucket: str = "sagemaker-mlops-demo-bucket"
    prefix: str = "mlops-demo"

    # --- Compute ----------------------------------------------------------
    processing_instance_type: str = "ml.m5.xlarge"
    processing_instance_count: int = 1
    training_instance_type: str = "ml.m5.xlarge"
    framework_version: str = "1.2-1"  # scikit-learn container version

    # --- Cost: managed spot training -------------------------------------
    use_spot_training: bool = True
    max_runtime_seconds: int = 3600
    max_wait_seconds: int = 7200  # only used when use_spot_training is True

    # --- Quality gate -----------------------------------------------------
    # The pipeline only registers a model whose evaluation accuracy clears
    # this bar. This is the single most important MLOps guardrail.
    min_accuracy: float = 0.80

    def s3_uri(self, *parts: str) -> str:
        tail = "/".join(p.strip("/") for p in parts)
        return f"s3://{self.bucket}/{self.prefix}/{tail}"
