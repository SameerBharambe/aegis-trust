terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

variable "environment" {
  type    = string
  default = "prod"
}

resource "aws_s3_bucket" "otel_flywheel_lakehouse" {
  bucket = "aegis-trust-flywheel-${var.environment}"
}

resource "aws_s3_bucket_server_side_encryption_configuration" "flywheel_sse" {
  bucket = aws_s3_bucket.otel_flywheel_lakehouse.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}
