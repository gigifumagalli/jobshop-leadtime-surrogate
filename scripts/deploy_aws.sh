#!/usr/bin/env bash
# First deployment of the service on AWS Lambda: Docker image -> ECR -> Lambda function -> public address (Function URL).
# Needs Docker and the AWS CLI, logged in. Usage, from the repository root:  scripts/deploy_aws.sh [name] [image tag]
set -euo pipefail

NAME="${1:-jobshop-surrogate}"   # name of everything that is created: repository, role, log group, function
TAG="${2:-lambda-v1}"
export AWS_REGION="${AWS_REGION:-eu-north-1}" AWS_PAGER=""

# Image and function must have the same processor type, otherwise the function stops with "exec format error"
case "$(uname -m)" in
  arm64 | aarch64) PLATFORM="linux/arm64" ARCH="arm64" ;;
  *) PLATFORM="linux/amd64" ARCH="x86_64" ;;
esac

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="${ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE="${REGISTRY}/${NAME}:${TAG}"

echo "1/4 Build the image (${PLATFORM})"
# Without --provenance=false Docker adds a second manifest, which Lambda does not accept
docker buildx build --platform "${PLATFORM}" --provenance=false --load -t "${IMAGE}" .

echo "2/4 Push it to ECR"
aws ecr create-repository --repository-name "${NAME}" --image-tag-mutability IMMUTABLE > /dev/null
aws ecr get-login-password | docker login --username AWS --password-stdin "${REGISTRY}"
docker push --quiet "${IMAGE}"

echo "3/4 Create the role, the log and the function"
aws iam create-role --role-name "${NAME}" --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' > /dev/null
aws iam attach-role-policy --role-name "${NAME}" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole   # only the right to write logs
aws logs create-log-group --log-group-name "/aws/lambda/${NAME}"
aws logs put-retention-policy --log-group-name "/aws/lambda/${NAME}" --retention-in-days 30
sleep 15   # a new role needs a few seconds before Lambda can use it
aws lambda create-function --function-name "${NAME}" --package-type Image --code "ImageUri=${IMAGE}" \
  --architectures "${ARCH}" --memory-size 2048 --timeout 60 --role "arn:aws:iam::${ACCOUNT}:role/${NAME}" > /dev/null
aws lambda wait function-active-v2 --function-name "${NAME}"

echo "4/4 Open the public address"
aws lambda create-function-url-config --function-name "${NAME}" --auth-type NONE > /dev/null
# Both permissions are needed: with only the first one the address answers 403
aws lambda add-permission --function-name "${NAME}" --statement-id PublicUrl \
  --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE > /dev/null
aws lambda add-permission --function-name "${NAME}" --statement-id PublicInvokeViaUrl \
  --action lambda:InvokeFunction --principal '*' --invoked-via-function-url > /dev/null

URL="$(aws lambda get-function-url-config --function-name "${NAME}" --query FunctionUrl --output text)"
echo "Done: ${URL}docs"
