#!/usr/bin/env bash
# Remove the qih web platform from AWS (stacks, site files, images).
set -euo pipefail
REGION="${AWS_REGION:-$(aws configure get region || true)}"; REGION="${REGION:-us-east-1}"
BUCKET="$(aws cloudformation describe-stacks --region "$REGION" --stack-name qih-app \
  --query "Stacks[0].Outputs[?OutputKey=='SiteBucketName'].OutputValue" --output text 2>/dev/null || true)"
[ -n "$BUCKET" ] && [ "$BUCKET" != None ] && aws s3 rm "s3://$BUCKET" --recursive --region "$REGION"
aws cloudformation delete-stack --region "$REGION" --stack-name qih-app
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name qih-app
IDS="$(aws ecr list-images --region "$REGION" --repository-name qih-api --query 'imageIds[*]' --output json 2>/dev/null || echo '[]')"
[ "$IDS" != "[]" ] && aws ecr batch-delete-image --region "$REGION" --repository-name qih-api --image-ids "$IDS" >/dev/null
aws cloudformation delete-stack --region "$REGION" --stack-name qih-ecr
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name qih-ecr
echo "removed"
