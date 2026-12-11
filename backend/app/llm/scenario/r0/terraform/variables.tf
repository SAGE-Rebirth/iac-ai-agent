variable "region" {
  description = "AWS region for every resource"
  type        = string
  default     = "us-east-1"
}

variable "vpc_cidr" {
  description = "Address range for the data network. Must not overlap with the cluster VPC."
  type        = string
  default     = "10.40.0.0/16"
}

variable "cluster_cidr" {
  description = "Address range of the EKS cluster VPC, which may connect to Postgres"
  type        = string
}

variable "backup_retention_days" {
  description = "Point-in-time recovery window"
  type        = number
  default     = 14
}
