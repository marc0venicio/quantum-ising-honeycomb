#!/usr/bin/env bash
# Deploy the qih web platform to AWS (API on Lambda, site on S3 + CloudFront).
#
#   infra/aws/deploy.sh                 # region from AWS_REGION or the CLI default
#   BUDGET_EMAIL=you@example.org infra/aws/deploy.sh   # also creates a cost alert
#
# Idempotent: re-running builds a new image, updates the stacks and re-uploads
# the site.  Remove everything with infra/aws/destroy.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/infra/aws"
REGION="${AWS_REGION:-$(aws configure get region || true)}"
REGION="${REGION:-us-east-1}"
ECR_STACK=qih-ecr
APP_STACK=qih-app
SECRET_FILE="$HERE/.origin-secret"       # git-ignored; reused across deploys
# Site settings (custom domain); environment variables override the file.
# shellcheck source=/dev/null
[ -f "$HERE/config.env" ] && . "$HERE/config.env"

out() { aws cloudformation describe-stacks --region "$REGION" --stack-name "$1" \
          --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text; }

echo "==> region $REGION, account $(aws sts get-caller-identity --query Account --output text)"

echo "==> 1/5 container registry"
aws cloudformation deploy --region "$REGION" --stack-name "$ECR_STACK" \
  --template-file "$HERE/ecr.yml" --no-fail-on-empty-changeset
REPO="$(out "$ECR_STACK" RepositoryUri)"

echo "==> 2/5 API image"
TAG="$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet || echo -dirty)-$(date +%s)"
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPO%%/*}"
# Lambda rejects OCI indexes and BuildKit attestations: build and push a single
# Docker v2 manifest straight from the builder.
docker build --provenance=false --sbom=false -f "$ROOT/api/Dockerfile" --target lambda \
  --output "type=image,name=$REPO:$TAG,push=true,oci-mediatypes=false" "$ROOT"
IMAGE="$(aws ecr describe-images --region "$REGION" --repository-name qih-api \
  --image-ids imageTag="$TAG" --query 'imageDetails[0].imageDigest' --output text)"
IMAGE_URI="$REPO@$IMAGE"

echo "==> 3/5 Lambda + S3 + CloudFront"
[ -s "$SECRET_FILE" ] || { umask 077; openssl rand -hex 32 > "$SECRET_FILE"; }
aws cloudformation deploy --region "$REGION" --stack-name "$APP_STACK" \
  --template-file "$HERE/app.yml" --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
  --parameter-overrides ImageUri="$IMAGE_URI" OriginSecret="$(cat "$SECRET_FILE")" \
    BudgetEmail="${BUDGET_EMAIL:-}" DomainName="${DOMAIN_NAME:-}" HostedZoneId="${HOSTED_ZONE_ID:-}"
BUCKET="$(out "$APP_STACK" SiteBucketName)"
DIST="$(out "$APP_STACK" DistributionId)"
URL="$(out "$APP_STACK" SiteUrl)"

echo "==> 4/5 website"
( cd "$ROOT/web" && npm ci --no-audit --no-fund && npm run build )
aws s3 sync "$ROOT/web/dist/assets" "s3://$BUCKET/assets" --region "$REGION" \
  --cache-control "public,max-age=31536000,immutable"
aws s3 sync "$ROOT/web/dist" "s3://$BUCKET" --region "$REGION" --delete \
  --exclude "assets/*" --cache-control "no-cache"
aws s3 sync "$ROOT/web/dist/assets" "s3://$BUCKET/assets" --region "$REGION" --delete \
  --cache-control "public,max-age=31536000,immutable"
aws cloudfront create-invalidation --distribution-id "$DIST" --paths "/index.html" "/" >/dev/null

echo "==> 5/5 smoke test"
for i in $(seq 1 30); do
  code="$(curl -s -o /dev/null -w '%{http_code}' "$URL/api/health" || true)"
  [ "$code" = 200 ] && break; sleep 10
done
curl -fsS "$URL/api/health"; echo
curl -fsS -X POST "$URL/api/saddle-point" -H 'Content-Type: application/json' \
  -d '{"h":0,"Omega":1}' | head -c 200; echo
echo "==> done: $URL"
