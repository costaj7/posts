variable "aws_region" {
  description = "Região AWS"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Ambiente lógico (dev, staging, prod)"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "O ambiente deve ser dev, staging ou prod."
  }
}

variable "account_id" {
  description = "ID da conta AWS (sufixo de buckets globais)"
  type        = string
}

variable "vpc_id" {
  description = "VPC existente para o cluster EKS"
  type        = string
}

variable "private_subnet_ids" {
  description = "Sub-redes privadas para os nós do EKS"
  type        = list(string)
}
