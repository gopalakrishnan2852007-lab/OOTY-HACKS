# Frontend

This directory contains the frontend application for **OOTY HACKS**.

## Development Responsibilities

- Design and build the user interface and user experience flows.
- Implement client-side state management, navigation, and form validation.
- Handle loading, empty, and error states cleanly for all API interactions.
- Integrate with backend endpoints strictly according to [../docs/api-contract.md](../docs/api-contract.md).
- Ensure responsive layout and basic accessibility for the hackathon demo.
- Store shared static media (logos, pitch visuals, screenshots) in [../assets/](../assets/) when appropriate.

## Setup Instructions

[TBD: Document runtime prerequisites, installation steps, environment variables, and local run/build commands once the frontend stack is selected.]

- **Prerequisites:** [TBD]
- **Environment Variables:** [TBD — e.g., API base URL in a local `.env` file, never committed]
- **Install Dependencies:** [TBD]
- **Start Development Server:** [TBD]
- **Build for Production / Demo:** [TBD]

## Integration Notes

- **Branch:** Work on the `frontend` branch (see [../CONTRIBUTING.md](../CONTRIBUTING.md)).
- **API Contract:** Treat [../docs/api-contract.md](../docs/api-contract.md) as the single source of truth for endpoint paths, HTTP methods, request payloads, response shapes, and error codes.
- **Architecture:** Refer to [../docs/solution-architecture.md](../docs/solution-architecture.md) for system boundaries and data flow.
- **Contract Changes:** Coordinate with the backend owner before assuming any new or modified endpoint field; update `docs/api-contract.md` first or in the same PR.
- **Local Testing:** Document any mock data strategy or proxy/CORS settings here once established: [TBD].
