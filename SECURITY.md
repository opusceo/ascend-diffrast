# Security and provenance

Only build reviewed sources in an unprivileged environment. CMake, Python build hooks and examples execute code. Check artifact hashes against a trusted manifest. Supply trusted meshes, finite tensor inputs and valid triangle indices. Do not treat raw extension entry points or serialized cache state as a sandbox. Keep index validation enabled on external inputs. Avoid loading untrusted archives.

This is an independent clean-room implementation. No NVIDIA source or binaries are required. The toolkit, drivers, PyTorch, torch_npu and optional libraries are external dependencies with their own licenses. Review vendor advisories for the exact deployed stack. Version pins describe the tested interface and do not certify a vulnerability-free installation.

Report a suspected issue privately to the repository maintainer with the package checksum, environment and a minimal synthetic example. Remove credentials, machine identifiers and private datasets from logs.
