# Security policy

## Supported versions

Security fixes go into the latest release.

## Reporting a vulnerability

Please do not open a public issue. Use
[private vulnerability reporting](https://github.com/BODHEESH/bodhi-watermark-remover/security/advisories/new)
and include the version, the steps to reproduce the problem, and its effect. If that page is
not available, open an issue that only asks for a private contact, without any details.

## Things to know

- Videos are decoded by the FFmpeg on your system. Keep it up to date, particularly if you process files from people you do not know.
- The LaMa model is checked against a known SHA-256 when it is downloaded. A file that you pass with `model_path` is not checked. TorchScript files can run code, so only use files you trust.
- Inpainting plug-ins are ordinary Python packages and run with your permissions.
