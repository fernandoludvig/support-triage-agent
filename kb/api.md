# API

## Authentication
API requests authenticate with a bearer token created in Settings, Developers, API keys.
Tokens are shown once at creation and cannot be retrieved later. A token can be revoked at
any time and revocation takes effect within 30 seconds.

## Rate limits
The API allows 600 requests per minute per workspace on the Team plan and 3000 on Business.
Exceeding the limit returns HTTP 429 with a Retry-After header in seconds. Rate limits are
counted per workspace, not per token.

## Webhooks
Webhooks are delivered at least once and may be duplicated, so consumers must be idempotent
using the event id. Fluxo retries a failed delivery 5 times with exponential backoff over
roughly 6 hours, then marks the endpoint as failing and emails the workspace Admins.

## Errors
The API returns 400 for schema violations, 401 for an invalid or revoked token, 403 when the
token lacks the required scope, 404 for unknown resources and 429 when rate limited. Every
error body contains a machine readable code field and a human readable message field.
