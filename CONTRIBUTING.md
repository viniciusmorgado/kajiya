# Contributor Guidelines

Welcome! kajiya was created at Embark Studios and is now maintained
independently. We're glad you're interested in contributing, and we welcome
contributions from people of all backgrounds.

Questions, ideas and reports go to the
[issue tracker](https://github.com/viniciusmorgado/kajiya/issues).

## Issues

### Feature Requests

If you have ideas or how to improve the project, you can suggest features by opening a GitHub issue. Make sure to include details about the feature or change, and describe any uses cases it would enable.

Feature requests will be tagged as `enhancement` and their status will be updated in the comments of the issue.

### Bugs

When reporting a bug or unexpected behaviour, make sure your issue describes steps to reproduce the behaviour, including the platform and GPU you were using, what steps you took, and any error messages (running the viewer with `--graphics-debugging` adds the Vulkan validation messages).

Reproducible bugs will be tagged as `bug` and their status will be updated in the comments of the issue.

### Wontfix

Issues will be closed and tagged as `wontfix` if we decide that we do not wish to implement it, usually due to being misaligned with the project vision or out of scope. We will comment on the issue with more detailed reasoning.

## Contribution Workflow

### Open Issues

If you're ready to contribute, start by looking at our open issues tagged as [`help wanted`](../../issues?q=is%3Aopen+is%3Aissue+label%3A"help+wanted") or [`good first issue`](../../issues?q=is%3Aopen+is%3Aissue+label%3A"good+first+issue").

You can comment on the issue to let others know you're interested in working on it or to ask questions.

### Making Changes

1. Fork the repository.

2. Create a new feature branch.

3. Make your changes. Ensure that there are no build errors by running the project with your changes locally, and that `cargo fmt --check`, `cargo clippy --workspace --all-targets` and `cargo test --workspace` pass.

4. Open a pull request with a name and description of what you did. You can read more about working with pull requests on GitHub [here](https://help.github.com/en/articles/creating-a-pull-request-from-a-fork).

5. A maintainer will review your pull request and may ask you to make changes.

## Code Guidelines

### Rust

Format the code with `rustfmt` and keep `clippy` free of warnings. Shaders are Rust too: see [Working on Rust shaders](docs/rust-shaders.md). The project does not accept HLSL, GLSL or compiled SPIR-V.

## Licensing

kajiya complies with the Rust standard licensing model (MIT + Apache 2.0) and is thereby licensed under a dual license, allowing licensees to choose either MIT OR Apache-2.0 at their option.

By providing a contribution, you confirm that it has been created by you and that you have the right to provide it under the Rust dual licence model (MIT + Apache 2.0). If you want to contribute something that is not your original creation, say so in the pull request, including details of its source and of any license or other restriction.

Please also note that the project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md) to ensure that it is a welcoming place for everyone to contribute. By participating, you agree to keep to the Contributor Code of Conduct.
