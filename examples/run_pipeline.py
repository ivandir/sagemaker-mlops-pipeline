#!/usr/bin/env python3
"""Build and deploy the pipeline against a real account.

    # after `cdk deploy` has created the infra, plug in its outputs:
    python examples/run_pipeline.py \
        --role-arn   arn:aws:iam::123456789012:role/SagemakerMlopsInfra-PipelineExecutionRole... \
        --bucket     sagemakermlopsinfra-artifactsbucket... \
        --start

Needs AWS credentials. Without --start it only upserts the pipeline definition
so you can inspect it in SageMaker Studio before running.
"""

import argparse

from sagemaker_mlops.config import PipelineConfig
from sagemaker_mlops.pipeline import upsert_and_optionally_start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--no-spot", action="store_true", help="Disable managed spot training")
    parser.add_argument("--start", action="store_true", help="Start a run after upsert")
    args = parser.parse_args()

    config = PipelineConfig(
        role_arn=args.role_arn,
        bucket=args.bucket,
        region=args.region,
        use_spot_training=not args.no_spot,
    )
    pipeline = upsert_and_optionally_start(config, start=args.start)
    print(f"Upserted pipeline: {pipeline.name}")
    if args.start:
        print("Started a pipeline execution.")


if __name__ == "__main__":
    main()
