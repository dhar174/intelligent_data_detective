# Security Policy

## Supported Versions

This project does not currently publish numbered releases or maintain a release-specific support table. Security fixes are applied to the current `main` branch and the maintained v5 implementation, including the canonical Python modules and the `IntelligentDataDetective_beta_v5_patched.ipynb` notebook.

| Version or line | Supported |
| --- | --- |
| `main` and the maintained v5 implementation | :white_check_mark: |
| Legacy and archived versions | :x: |

Please reproduce suspected vulnerabilities on the latest `main` revision before reporting them. Older notebooks and modules in `legacy_versions/` are reference material and do not receive security fixes.

## Reporting a Vulnerability

Please report vulnerabilities privately through [GitHub private vulnerability reporting](https://github.com/dhar174/intelligent_data_detective/security/advisories/new). Do not open a public issue for an unpatched vulnerability.

Include enough detail to reproduce and assess the issue, such as:

- the affected file, notebook, module, or workflow area;
- the commit or notebook revision tested;
- environment details, including Python and dependency versions;
- reproduction steps or a minimal proof of concept;
- the likely impact and any relevant data or secrets involved; and
- whether the report contains any sensitive dataset or credentials.

Please remove API keys, datasets, credentials, and other secrets from reports and attachments. This project can load and process external datasets and integrates with LangChain/LangGraph, LLM providers, Tavily, file output, memory stores, and optional local OpenAI-compatible services; reports that involve these integrations should specify the configuration and permissions used.

## Triage and Response

The maintainer will review reports to confirm the affected code, assess impact and exploitability, and determine remediation. Reports that are not reproducible or fall outside project scope may be declined with an explanation.

For a report that is accepted:

1. the maintainer may request additional reproduction details or a private test case;
2. a fix or mitigation will be prepared privately where practical;
3. the maintainer will coordinate with the reporter before public disclosure; and
4. a GitHub security advisory or patch may be published after a fix is available.

Response timing may vary because this is maintained as an open-source project. If you do not receive an update after a reasonable period, you may follow up through the same private advisory thread.

## Coordinated Disclosure

Please do not publicly disclose a vulnerability before a fix or mitigation is available and the maintainer has had an opportunity to coordinate disclosure. Credit can be included in the advisory with the reporter's agreement.
