"""Synthesis tests for the CDK infrastructure stack — no AWS account needed."""

import aws_cdk as cdk
from aws_cdk import assertions

from sagemaker_mlops.infra_stack import MlopsInfraStack


def _template() -> assertions.Template:
    app = cdk.App()
    stack = MlopsInfraStack(
        app,
        "TestInfra",
        env=cdk.Environment(account="111111111111", region="us-east-1"),
    )
    return assertions.Template.from_stack(stack)


def test_creates_core_resources():
    template = _template()
    template.resource_count_is("AWS::S3::Bucket", 1)
    template.resource_count_is("AWS::SageMaker::ModelPackageGroup", 1)
    # Note: CDK adds a second IAM role for the bucket auto-delete custom
    # resource, so the count isn't 1. The SageMaker execution role itself is
    # asserted in test_role_assumed_by_sagemaker.


def test_bucket_is_private_and_versioned():
    template = _template()
    template.has_resource_properties(
        "AWS::S3::Bucket",
        assertions.Match.object_like(
            {
                "VersioningConfiguration": {"Status": "Enabled"},
                "PublicAccessBlockConfiguration": {
                    "BlockPublicAcls": True,
                    "RestrictPublicBuckets": True,
                },
            }
        ),
    )


def test_role_assumed_by_sagemaker():
    template = _template()
    template.has_resource_properties(
        "AWS::IAM::Role",
        assertions.Match.object_like(
            {
                "AssumeRolePolicyDocument": {
                    "Statement": assertions.Match.array_with(
                        [
                            assertions.Match.object_like(
                                {
                                    "Action": "sts:AssumeRole",
                                    "Principal": {"Service": "sagemaker.amazonaws.com"},
                                }
                            )
                        ]
                    )
                }
            }
        ),
    )
