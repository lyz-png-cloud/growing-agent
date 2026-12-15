# Security and private data

This development preview runs locally. The offline demo and tests use fictional data. Optional live chat sends messages and eligible context to the configured endpoint. Memory extraction and reflection can send further requests.

## Before you run chat

- Check the provider URL, model and any environment overrides. Use a trusted HTTPS endpoint. Keep credentials in a local `.env` or local process environment.
- Use a new checkout and an empty data directory. Opening an existing database can migrate it. Private research instances and shared or multi-user deployments are outside this edition's scope.
- Treat SQLite files, sidecars, backups, logs and diagnostic output as sensitive. This project does not provide application-level encryption of the database.
- A correction can change future retrieval while preserving historical rows. Logical forgetting cannot recall previously sent messages or erase independent copies.
- If a secret was exposed, revoke or rotate it with the provider before sharing any reproduction.

## Report a concern

Use **Security → Report a vulnerability** on GitHub if private reporting is available. If it is unavailable, request a private reporting channel from the maintainer without posting sensitive details. Do not post exploit details, credentials, databases, raw model replies or personal transcripts in public issues.

For a private report, include the version, operating system, observed impact and a minimal example using fictional inputs. State which data was stored and which data was eligible for a later request.
