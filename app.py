#!/usr/bin/env python3
"""CDK app entry point — provisions the MLOps infrastructure.

    cdk deploy

Defined separately from the SageMaker Pipeline so deploying infrastructure
doesn't pull in the sagemaker SDK.
"""

import aws_cdk as cdk

from sagemaker_mlops.infra_stack import MlopsInfraStack

app = cdk.App()
MlopsInfraStack(
    app,
    "SagemakerMlopsInfra",
    model_package_group_name="mlops-demo-models",
)
app.synth()
