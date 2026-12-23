# Security and privacy

Report suspected vulnerabilities privately to a repository maintainer through an established private channel. Use GitHub private vulnerability reporting if enabled. Avoid public issues or attachments. Include the affected revision, operating system, impact, preconditions and minimal synthetic reproduction. Omit real tokens, model data and machine names.

If a credential was exposed, revoke it with the provider, issue a replacement and check use. Contact the maintainer before changing shared history. Maintainers triage access and affected versions, reproduce with synthetic inputs, prepare a fix and coordinate disclosure after affected users have a mitigation.

Keep writable projects private. Only open trusted checkpoints and optional runtimes. Check the provider, immutable revision, licence and expected digest. Inspect MCP grants and output fields before approving. Pair clients on a controlled network, verify their certificate fingerprints separately and revoke unused pairings.

Before release run the [privacy audit](scripts/privacy_audit.py) with `python scripts/privacy_audit.py` and review the actual distribution, old refs, screenshots and source rights. Pattern matches require review. An empty report cannot establish that publication is safe.
