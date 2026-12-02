# Security

## Supported versions

The `main` branch is the public version.

## Reporting a problem

Do not open a public issue for a vulnerability, an exposed key, or an unexpected access path.

Write to [fingoue.rickywil@hotmail.com](mailto:fingoue.rickywil@hotmail.com) with:

- the file and the behavior involved
- the impact you see
- if you already have a way to reproduce it, the steps, without pasting a secret

## What the repository must not contain

Keys live in `.env`, never in git. Recordings, checkpoints, and database exports do not belong here either. If a key was pushed by mistake, revoke it with the provider, then report it by email.
