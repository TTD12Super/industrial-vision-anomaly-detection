# Inspectra workspace UI and workflow

## Navigation and task flow

The main navigation is organized around the operator's work: **New inspection**,
**Inspection history**, **Datasets**, **Training**, **Models**, and **Settings**.
The legacy dashboard and category/status routes remain addressable for
compatibility, but are not primary navigation destinations.

The expected managed-model workflow is:

1. Connect to the configured local management API in Settings. The administrator
   token stays in JavaScript memory and is not persisted in browser storage.
2. Import a supported dataset ZIP and select it for full validation.
3. Submit training only after the backend reports current eligibility. Follow
   the selected job's state, attempt history, progress and bounded logs.
4. Register only a succeeded candidate whose latest attempt has verified
   candidate integrity. Registration does not grant deployment authorization.
5. Review the registered version and its evaluation receipt. Activation is an
   explicit user action protected by backend exact-version authorization and
   confirmation. Rollback uses a freshly fetched active identity and backend
   stale-state protection.
6. Inspect one image per request. The backend assigns a category; the UI reports
   classifier confidence, decision score and localization evidence separately.
   History is independent of the active model and can include historical
   categories.

The frontend never treats a registered version as active, manufactures metrics,
or changes inference semantics. The backend remains authoritative for training
eligibility, candidate verification, authorization, activation and rollback.

## Visual system

The CSS uses a shared neutral surface palette, restrained accent color, spacing
and typography tokens, consistent form/control states, and reusable cards,
status badges and empty/error/loading states. Light, dark and system themes are
available. Layout shifts to a compact navigation on narrow screens and keeps
inspection results readable without changing their meaning.

Interactive status uses live regions where content changes asynchronously.
Controls have accessible names, focus indicators, labels, and disabled states;
the mobile navigation exposes expanded/collapsed state. Motion respects the
user's reduced-motion preference. Browser automation and assistive-technology
verification must be recorded separately from source-level accessibility
review.

## API and compatibility boundaries

Existing detection, categories, history, localization, and management request
contracts remain authoritative. Health adds only optional metadata: the
configured single-image size limit and, when available, the active model/version
IDs. No filesystem path, credential, or activation token is exposed. Existing
Exact-kNN decision and Raw PatchCore visualization semantics are unchanged.

Management screens call the existing `/api/v3` API. Tokens are not stored in
localStorage or embedded in reports. Polling is bounded to the selected active
job and is stopped when leaving the management route. Loading, empty, denied,
unavailable, and failure states remain distinct.

## Scope and verification

The frontend is a static dependency-free HTML/CSS/JavaScript client. Local
startup follows the commands in [frontend/README.md](../frontend/README.md).
The single-image limit is reported by `/api/health`; ZIP limits and archive
safety are enforced by the management service. Do not infer that passing
dataset validation guarantees training eligibility or deployment readiness.

Task 4 source-level regression covers navigation/startup, dynamic categories,
presentation, API contracts, training request guards, model registration
eligibility, and rollback request identity. Any browser acceptance statement
must identify whether it was automated or owner-reported; no new browser run is
claimed by this document.
