# API Contract

This document is the shared agreement between `frontend/` and `backend/`. Update this file whenever endpoints or payloads change.

- **Base URL:** `[TBD — e.g., local and deployed base URLs]`
- **Content Format:** `[TBD — e.g., JSON]`
- **Authentication Mechanism:** `[TBD — e.g., none, token header, session]`

## API Endpoint Placeholders

| Endpoint | HTTP Method | Purpose | Auth Required | Status |
| --- | --- | --- | --- | --- |
| `[TBD: /health]` | `GET` | Service health check | `[TBD]` | Planned |
| `[TBD: /resource]` | `GET` | Retrieve item(s) | `[TBD]` | Planned |
| `[TBD: /resource]` | `POST` | Create item | `[TBD]` | Planned |
| `[TBD: /resource/:id]` | `PUT` / `PATCH` | Update item | `[TBD]` | Planned |
| `[TBD: /resource/:id]` | `DELETE` | Delete item | `[TBD]` | Planned |

## HTTP Methods

Use standard HTTP method semantics:

- `GET`: Read data without modifying server state.
- `POST`: Create a new resource or trigger an action.
- `PUT` / `PATCH`: Replace or partially update an existing resource.
- `DELETE`: Remove an existing resource.

## Request Formats

[TBD: Document headers, path parameters, query parameters, and request body structure per endpoint.]

### Endpoint: `[METHOD] [PATH]`

- **Headers:** `[TBD]`
- **Path / Query Parameters:** `[TBD]`
- **Request Body:**
  ```text
  [TBD: Define required and optional fields with types and constraints]
  ```

## Response Formats

[TBD: Document success status codes and response payload structure per endpoint.]

### Success Response: `[STATUS CODE]`

```text
[TBD: Define response fields, types, and pagination/metadata if applicable]
```

## Error Handling

[TBD: Agree on a consistent error response structure and standard status codes across all endpoints.]

### Standard Error Format

```text
[TBD: e.g., error code, human-readable message, optional field-level details]
```

### Status Codes

| Status Code | Meaning | When to Return |
| --- | --- | --- |
| `400` | Bad Request | [TBD: Invalid input or missing required fields] |
| `401` | Unauthorized | [TBD: Missing or invalid authentication] |
| `403` | Forbidden | [TBD: Authenticated user lacks permission] |
| `404` | Not Found | [TBD: Requested resource does not exist] |
| `409` | Conflict | [TBD: Resource state conflict or duplicate] |
| `500` | Internal Server Error | [TBD: Unexpected server error] |
