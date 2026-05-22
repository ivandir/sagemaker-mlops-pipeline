"""An end-to-end SageMaker MLOps pipeline template.

The package is intentionally split so the two halves don't drag each other's
dependencies in:

- :mod:`sagemaker_mlops.pipeline` builds the SageMaker Pipeline DAG (needs the
  ``sagemaker`` SDK). Import :func:`build_pipeline` and :class:`PipelineConfig`.
- :mod:`sagemaker_mlops.infra_stack` is the AWS CDK stack that provisions the
  surrounding infrastructure (needs ``aws-cdk-lib``).

Import the submodule you actually need rather than relying on this package
importing both for you.
"""

__version__ = "0.1.0"
