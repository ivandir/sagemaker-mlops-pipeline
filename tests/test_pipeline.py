"""Tests for the SageMaker Pipeline DAG.

These build the pipeline object with dummy config and introspect its structure.
They deliberately do NOT call ``pipeline.definition()`` or ``upsert()`` — those
make AWS calls (code upload, image resolution). Construction alone is offline,
which is exactly the property that makes the pipeline unit-testable.
"""

from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

from sagemaker_mlops.config import PipelineConfig
from sagemaker_mlops.pipeline import build_pipeline


def _pipeline():
    return build_pipeline(PipelineConfig(use_spot_training=True))


def test_pipeline_has_expected_top_level_steps():
    pipeline = _pipeline()
    names = [s.name for s in pipeline.steps]
    assert names == ["Preprocess", "Train", "Evaluate", "CheckAccuracy"]


def test_step_types():
    pipeline = _pipeline()
    by_name = {s.name: s for s in pipeline.steps}
    assert isinstance(by_name["Preprocess"], ProcessingStep)
    assert isinstance(by_name["Train"], TrainingStep)
    assert isinstance(by_name["Evaluate"], ProcessingStep)
    assert isinstance(by_name["CheckAccuracy"], ConditionStep)


def test_register_is_gated_behind_the_condition():
    pipeline = _pipeline()
    gate = next(s for s in pipeline.steps if s.name == "CheckAccuracy")
    # The registration only happens on the pass branch.
    gated_names = " ".join(str(s.name) for s in gate.if_steps)
    assert "RegisterModel" in gated_names
    assert gate.else_steps == []


def test_parameters_are_exposed():
    pipeline = _pipeline()
    param_names = {p.name for p in pipeline.parameters}
    assert {
        "InputDataUrl",
        "ProcessingInstanceCount",
        "MinAccuracy",
        "ModelApprovalStatus",
    } <= param_names


def test_spot_training_toggles_estimator_flags():
    spot = build_pipeline(PipelineConfig(use_spot_training=True))
    train = next(s for s in spot.steps if s.name == "Train")
    assert train.estimator.use_spot_instances is True
    assert train.estimator.max_wait == 7200

    no_spot = build_pipeline(PipelineConfig(use_spot_training=False))
    train2 = next(s for s in no_spot.steps if s.name == "Train")
    assert not train2.estimator.use_spot_instances
