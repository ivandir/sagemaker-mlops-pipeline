"""The SageMaker Pipeline DAG.

The pipeline encodes the path a model takes from raw data to the Model Registry:

    Preprocess  →  Train  →  Evaluate  →  CheckAccuracy ──(pass)──►  RegisterModel
                                              │
                                              └──(fail)──►  (stop, nothing registered)

The quality gate is the point of the whole thing. A model that doesn't clear
``min_accuracy`` never reaches the registry, so a bad training run can't be
promoted by accident.

Building the pipeline object makes no AWS calls — it's pure construction. The
calls happen when you ``upsert`` or ``start`` it, which is why this module can
be unit-tested without an account.
"""

from __future__ import annotations

import os

import boto3
import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.parameters import (
    ParameterFloat,
    ParameterInteger,
    ParameterString,
)
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

from .config import PipelineConfig

# Scripts that run inside the SageMaker containers. Resolved relative to the
# repo root so the pipeline can be built from anywhere.
_SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
_SCRIPTS_DIR = os.path.normpath(_SCRIPTS_DIR)


def _pipeline_session(config: PipelineConfig) -> PipelineSession:
    """A PipelineSession that won't reach for the network during construction.

    Passing ``default_bucket`` explicitly avoids the STS/S3 lookup the SDK would
    otherwise make the first time ``default_bucket()`` is called.
    """
    boto_session = boto3.Session(region_name=config.region)
    return PipelineSession(boto_session=boto_session, default_bucket=config.bucket)


def build_pipeline(config: PipelineConfig | None = None) -> Pipeline:
    """Build (but do not deploy) the MLOps SageMaker Pipeline."""
    config = config or PipelineConfig()
    session = _pipeline_session(config)

    # --- Parameters: overridable per execution without editing code -------
    input_data = ParameterString(
        name="InputDataUrl", default_value=config.s3_uri("input", "data.csv")
    )
    processing_count = ParameterInteger(
        name="ProcessingInstanceCount", default_value=config.processing_instance_count
    )
    min_accuracy = ParameterFloat(
        name="MinAccuracy", default_value=config.min_accuracy
    )
    approval_status = ParameterString(
        name="ModelApprovalStatus", default_value="PendingManualApproval"
    )

    # --- Step 1: Preprocess ----------------------------------------------
    sklearn_processor = SKLearnProcessor(
        framework_version=config.framework_version,
        role=config.role_arn,
        instance_type=config.processing_instance_type,
        instance_count=processing_count,
        base_job_name=f"{config.pipeline_name}-preprocess",
        sagemaker_session=session,
    )
    preprocess_step = ProcessingStep(
        name="Preprocess",
        processor=sklearn_processor,
        inputs=[
            ProcessingInput(source=input_data, destination="/opt/ml/processing/input")
        ],
        outputs=[
            ProcessingOutput(output_name="train", source="/opt/ml/processing/train"),
            ProcessingOutput(
                output_name="validation", source="/opt/ml/processing/validation"
            ),
            ProcessingOutput(output_name="test", source="/opt/ml/processing/test"),
        ],
        code=os.path.join(_SCRIPTS_DIR, "preprocessing.py"),
    )

    # --- Step 2: Train (optionally on managed spot) ----------------------
    spot_kwargs = {}
    if config.use_spot_training:
        spot_kwargs = {
            "use_spot_instances": True,
            "max_run": config.max_runtime_seconds,
            "max_wait": config.max_wait_seconds,
        }
    estimator = SKLearn(
        entry_point="train.py",
        source_dir=_SCRIPTS_DIR,
        framework_version=config.framework_version,
        py_version="py3",
        role=config.role_arn,
        instance_type=config.training_instance_type,
        instance_count=1,
        base_job_name=f"{config.pipeline_name}-train",
        output_path=config.s3_uri("models"),
        sagemaker_session=session,
        **spot_kwargs,
    )
    train_step = TrainingStep(
        name="Train",
        estimator=estimator,
        inputs={
            "train": TrainingInput(
                s3_data=preprocess_step.properties.ProcessingOutputConfig.Outputs[
                    "train"
                ].S3Output.S3Uri,
                content_type="text/csv",
            ),
            "validation": TrainingInput(
                s3_data=preprocess_step.properties.ProcessingOutputConfig.Outputs[
                    "validation"
                ].S3Output.S3Uri,
                content_type="text/csv",
            ),
        },
    )

    # --- Step 3: Evaluate -------------------------------------------------
    evaluation_report = PropertyFile(
        name="EvaluationReport", output_name="evaluation", path="evaluation.json"
    )
    evaluator = SKLearnProcessor(
        framework_version=config.framework_version,
        role=config.role_arn,
        instance_type=config.processing_instance_type,
        instance_count=1,
        base_job_name=f"{config.pipeline_name}-evaluate",
        sagemaker_session=session,
    )
    evaluate_step = ProcessingStep(
        name="Evaluate",
        processor=evaluator,
        inputs=[
            ProcessingInput(
                source=train_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=preprocess_step.properties.ProcessingOutputConfig.Outputs[
                    "test"
                ].S3Output.S3Uri,
                destination="/opt/ml/processing/test",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation", source="/opt/ml/processing/evaluation"
            )
        ],
        code=os.path.join(_SCRIPTS_DIR, "evaluate.py"),
        property_files=[evaluation_report],
    )

    # --- Step 4: Gate + Register -----------------------------------------
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=Join(
                on="/",
                values=[
                    evaluate_step.properties.ProcessingOutputConfig.Outputs[
                        "evaluation"
                    ].S3Output.S3Uri,
                    "evaluation.json",
                ],
            ),
            content_type="application/json",
        )
    )
    register_step = RegisterModel(
        name="RegisterModel",
        estimator=estimator,
        model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["text/csv"],
        response_types=["text/csv"],
        inference_instances=["ml.t2.medium", "ml.m5.large"],
        transform_instances=["ml.m5.large"],
        model_package_group_name=config.model_package_group_name,
        approval_status=approval_status,
        model_metrics=model_metrics,
    )

    accuracy_gate = ConditionGreaterThanOrEqualTo(
        left=JsonGet(
            step_name=evaluate_step.name,
            property_file=evaluation_report,
            json_path="metrics.accuracy.value",
        ),
        right=min_accuracy,
    )
    gate_step = ConditionStep(
        name="CheckAccuracy",
        conditions=[accuracy_gate],
        if_steps=[register_step],
        else_steps=[],
    )

    return Pipeline(
        name=config.pipeline_name,
        parameters=[input_data, processing_count, min_accuracy, approval_status],
        steps=[preprocess_step, train_step, evaluate_step, gate_step],
        sagemaker_session=session,
    )


def upsert_and_optionally_start(
    config: PipelineConfig, *, start: bool = False
) -> Pipeline:
    """Create/update the pipeline in SageMaker, optionally kicking off a run.

    This is the function that actually talks to AWS. It needs valid credentials
    and a real execution role.
    """
    pipeline = build_pipeline(config)
    pipeline.upsert(role_arn=config.role_arn)
    if start:
        pipeline.start()
    return pipeline
