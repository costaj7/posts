output "data_lake_bucket" {
  description = "Bucket do data lake (zonas raw/bronze/silver/gold)"
  value       = aws_s3_bucket.data_lake.bucket
}

output "artifacts_bucket" {
  description = "Bucket versionado de artefatos de modelo"
  value       = aws_s3_bucket.artifacts.bucket
}

output "ecr_repository_url" {
  description = "URL do repositório de imagens da API"
  value       = aws_ecr_repository.api.repository_url
}

output "eks_cluster_name" {
  description = "Nome do cluster EKS"
  value       = module.eks.cluster_name
}

output "api_irsa_role_arn" {
  description = "Role IRSA usada pela service account da API"
  value       = aws_iam_role.api_irsa.arn
}
