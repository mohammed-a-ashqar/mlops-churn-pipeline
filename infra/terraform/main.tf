# Deploys the churn model as a real-time SageMaker endpoint.
#
#   cd infra/terraform
#   terraform init
#   terraform apply -var="model_version=3" -var="image_uri=<account>.dkr.ecr.<region>.amazonaws.com/churn:latest"
#
# The model artefact is uploaded by the CI job to s3://<bucket>/models/<version>/model.tar.gz.
# Changing model_version creates a new endpoint configuration and SageMaker
# swaps traffic to it without downtime.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = var.region
}

resource "aws_s3_bucket" "artifacts" {
  bucket_prefix = "${var.project}-artifacts-"
  force_destroy = false
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

data "aws_iam_policy_document" "assume_sagemaker" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  name_prefix        = "${var.project}-sm-"
  assume_role_policy = data.aws_iam_policy_document.assume_sagemaker.json
}

# Least privilege: read model artefacts from this bucket only, write logs.
data "aws_iam_policy_document" "sagemaker" {
  statement {
    actions   = ["s3:GetObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.artifacts.arn, "${aws_s3_bucket.artifacts.arn}/*"]
  }
  statement {
    actions   = ["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    resources = ["*"]
  }
  statement {
    actions   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "cloudwatch:PutMetricData"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "sagemaker" {
  role   = aws_iam_role.sagemaker.id
  policy = data.aws_iam_policy_document.sagemaker.json
}

resource "aws_sagemaker_model" "churn" {
  name               = "${var.project}-v${var.model_version}"
  execution_role_arn = aws_iam_role.sagemaker.arn

  primary_container {
    image          = var.image_uri
    model_data_url = "s3://${aws_s3_bucket.artifacts.bucket}/models/${var.model_version}/model.tar.gz"
    environment = {
      MODEL_PATH = "/opt/ml/model/model.joblib"
    }
  }
}

resource "aws_sagemaker_endpoint_configuration" "churn" {
  name = "${var.project}-v${var.model_version}"

  production_variants {
    variant_name           = "champion"
    model_name             = aws_sagemaker_model.churn.name
    instance_type          = var.instance_type
    initial_instance_count = 1
  }

  # Capture a sample of requests/responses to S3 for drift monitoring.
  data_capture_config {
    enable_capture              = true
    initial_sampling_percentage = 20
    destination_s3_uri          = "s3://${aws_s3_bucket.artifacts.bucket}/capture"
    capture_options { capture_mode = "Input" }
    capture_options { capture_mode = "Output" }
  }

  lifecycle { create_before_destroy = true }
}

resource "aws_sagemaker_endpoint" "churn" {
  name                 = var.project
  endpoint_config_name = aws_sagemaker_endpoint_configuration.churn.name
}

# Alert when the endpoint starts failing.
resource "aws_cloudwatch_metric_alarm" "errors" {
  alarm_name          = "${var.project}-5xx"
  namespace           = "AWS/SageMaker"
  metric_name         = "Invocation5XXErrors"
  dimensions          = { EndpointName = aws_sagemaker_endpoint.churn.name, VariantName = "champion" }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 5
  comparison_operator = "GreaterThanThreshold"
}
