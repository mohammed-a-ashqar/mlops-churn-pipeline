variable "project" {
  type    = string
  default = "churn-model"
}

variable "region" {
  type    = string
  default = "eu-central-1"
}

variable "model_version" {
  description = "MLflow registry version promoted to production"
  type        = string
}

variable "image_uri" {
  description = "ECR image built from the repository Dockerfile"
  type        = string
}

variable "instance_type" {
  type    = string
  default = "ml.t2.medium"
}
