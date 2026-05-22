"""CDK stack for the infrastructure the pipeline runs on.

This provisions the three things you need before the SageMaker Pipeline can do
anything: somewhere to keep artifacts, a role for SageMaker to assume, and a
Model Package Group for the registry to write into.

    cdk deploy

The stack's outputs (bucket name, role ARN, model package group) feed straight
into ``PipelineConfig``.
"""

from __future__ import annotations

from aws_cdk import (
    CfnOutput,
    RemovalPolicy,
    Stack,
    aws_iam as iam,
    aws_s3 as s3,
    aws_sagemaker as sagemaker,
)
from constructs import Construct


class MlopsInfraStack(Stack):
    def __init__(
        self,
        scope: Construct,
        id: str,
        *,
        model_package_group_name: str = "mlops-demo-models",
        removal_policy: RemovalPolicy = RemovalPolicy.DESTROY,
        **kwargs,
    ) -> None:
        super().__init__(scope, id, **kwargs)

        # Artifacts bucket: versioned so model lineage is recoverable.
        self.artifacts_bucket = s3.Bucket(
            self,
            "ArtifactsBucket",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            versioned=True,
            removal_policy=removal_policy,
            auto_delete_objects=removal_policy == RemovalPolicy.DESTROY,
        )

        # Execution role SageMaker assumes for processing/training/registry.
        # AmazonSageMakerFullAccess is the template default for a quick start;
        # scope this down to the specific actions you use before production.
        self.execution_role = iam.Role(
            self,
            "PipelineExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Execution role for the MLOps SageMaker Pipeline",
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSageMakerFullAccess"
                )
            ],
        )
        self.artifacts_bucket.grant_read_write(self.execution_role)

        # Model Registry group the pipeline registers approved models into.
        self.model_package_group = sagemaker.CfnModelPackageGroup(
            self,
            "ModelPackageGroup",
            model_package_group_name=model_package_group_name,
            model_package_group_description="Models promoted by the MLOps pipeline quality gate",
        )

        CfnOutput(self, "ArtifactsBucketName", value=self.artifacts_bucket.bucket_name)
        CfnOutput(self, "ExecutionRoleArn", value=self.execution_role.role_arn)
        CfnOutput(
            self,
            "ModelPackageGroupName",
            value=model_package_group_name,
        )
