output "endpoint_name" {
  value = aws_sagemaker_endpoint.churn.name
}

output "artifacts_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}
