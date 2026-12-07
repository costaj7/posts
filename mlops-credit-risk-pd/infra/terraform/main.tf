# =============================================================================
# Infraestrutura como código (AWS) — fundação da plataforma de MLOps
# Escopo didático: data lake, artefatos, registry de imagens, EKS e logs.
# NÃO aplicar em produção sem revisão de segurança/custos.
# =============================================================================
terraform {
  required_version = ">= 1.7.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.60"
    }
  }
  # Backend remoto com state locking (descomentar e criar o bucket antes):
  # backend "s3" {
  #   bucket         = "creditflow-tfstate"
  #   key            = "mlops/terraform.tfstate"
  #   region         = "us-east-1"
  #   dynamodb_table = "creditflow-tfstate-lock"
  #   encrypt        = true
  # }
}

provider "aws" {
  region = var.aws_region
  default_tags {
    tags = local.tags
  }
}

locals {
  tags = {
    Projeto     = "creditflow-pd"
    Ambiente    = var.environment
    Dominio     = "mlops"
    Gerencia    = "terraform"
    Classificacao = "dados-financeiros"
  }
}

# ---------------------------------------------------------------------------
# Criptografia gerenciada pelo cliente (KMS)
# ---------------------------------------------------------------------------
resource "aws_kms_key" "mlops" {
  description             = "Chave KMS para data lake, artefatos e logs do CrediFlow PD"
  deletion_window_in_days = 30
  enable_key_rotation     = true
}

resource "aws_kms_alias" "mlops" {
  name          = "alias/creditflow-pd-${var.environment}"
  target_key_id = aws_kms_key.mlops.key_id
}

# ---------------------------------------------------------------------------
# Data lake (DataOps): zonas raw/bronze/silver/gold + versionamento
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "data_lake" {
  bucket = "creditflow-pd-datalake-${var.environment}-${var.account_id}"
}

resource "aws_s3_bucket_versioning" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.mlops.arn
    }
  }
}

resource "aws_s3_bucket_public_access_block" "data_lake" {
  bucket                  = aws_s3_bucket.data_lake.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id
  rule {
    id     = "raw-para-glacier"
    status = "Enabled"
    filter { prefix = "raw/" }
    transition {
      days          = 90
      storage_class = "GLACIER"
    }
  }
}

# ---------------------------------------------------------------------------
# Artefatos de modelo (MLOps): versionamento + imutabilidade
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "artifacts" {
  bucket = "creditflow-pd-artifacts-${var.environment}-${var.account_id}"
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.mlops.arn
    }
  }
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------------------------------------------------------------------------
# Registry de imagens (DevOps): scan e tag imutável
# ---------------------------------------------------------------------------
resource "aws_ecr_repository" "api" {
  name                 = "creditflow-pd"
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "KMS"
    kms_key         = aws_kms_key.mlops.arn
  }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Manter as 20 imagens mais recentes"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 20
      }
      action = { type = "expire" }
    }]
  })
}

# ---------------------------------------------------------------------------
# Observabilidade centralizada
# ---------------------------------------------------------------------------
resource "aws_cloudwatch_log_group" "api" {
  name              = "/creditflow/pd-api/${var.environment}"
  retention_in_days = 30
  kms_key_id        = aws_kms_key.mlops.arn
}

# ---------------------------------------------------------------------------
# Cluster Kubernetes gerenciado (DevOps) com IRSA para acesso ao S3
# ---------------------------------------------------------------------------
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.24"

  cluster_name    = "creditflow-${var.environment}"
  cluster_version = "1.30"

  vpc_id     = var.vpc_id
  subnet_ids = var.private_subnet_ids

  cluster_endpoint_public_access = false

  eks_managed_node_groups = {
    serving = {
      min_size       = 2
      max_size       = 6
      desired_size   = 2
      instance_types = ["m6i.large"]
      capacity_type  = "ON_DEMAND"
    }
  }

  enable_irsa = true
  tags        = local.tags
}

data "aws_iam_policy_document" "api_s3" {
  statement {
    actions   = ["s3:GetObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.artifacts.arn, "${aws_s3_bucket.artifacts.arn}/*"]
  }
}

resource "aws_iam_policy" "api_s3" {
  name   = "creditflow-pd-api-s3-${var.environment}"
  policy = data.aws_iam_policy_document.api_s3.json
}

resource "aws_iam_role" "api_irsa" {
  name = "creditflow-pd-api-irsa-${var.environment}"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Principal = {
        Federated = module.eks.oidc_provider_arn
      }
      Action = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${module.eks.oidc_provider}:sub" = "system:serviceaccount:creditflow:creditflow-pd-api"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "api_s3" {
  role       = aws_iam_role.api_irsa.name
  policy_arn = aws_iam_policy.api_s3.arn
}
