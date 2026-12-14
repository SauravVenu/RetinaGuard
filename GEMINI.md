<!-- GSD:project-start source:PROJECT.md -->
## Project

**RetinaGuard**

RetinaGuard is an explainable diabetic retinopathy (DR) educational screening prototype that accepts retinal fundus images, evaluates image quality using OpenCV heuristics, predicts one of five DR severity grades (0–4 on the ICDR scale) using PyTorch EfficientNet models, flags low-confidence or high-uncertainty predictions, and generates Grad-CAM visual heatmaps explaining the model's focus. It pairs a Google Colab GPU training and evaluation workflow with a local FastAPI inference backend and a React/Next.js web interface. RetinaGuard is an educational screening prototype and is explicitly not a clinically validated diagnostic system.

**Core Value:** Deliver an honest, leakage-free, explainable DR severity-grading prototype that prioritizes real-world generalization and transparent error reporting over inflated benchmark accuracy.

### Constraints

- **Timeline**: 10 days end-to-end — forces disciplined scope, fast Colab iteration, and lightweight EfficientNet-B0/B2 backbones.
- **Compute & Budget**: Free Google Colab GPU and free tools only — avoid excessive multi-model ensembles or heavy hyperparameter grid searches.
- **Scientific Honesty & Anti-Leakage**: Perceptual-hash duplicate grouping on APTOS, strict train/val/test isolation, no tuning on test/external sets, and transparent reporting of per-class weaknesses and internal-vs-external drop.
- **Data Privacy & Public Repo Safety**: Never upload datasets (APTOS/IDRiD/Messidor-2), credentials, `.env` files, or large model weights to GitHub.
- **Reuse Existing Workspace**: Build directly on the existing directory layout, docs, and manifests without duplicating files.
- **Medical Safety Framing**: Prominently label UI, API metadata, and documentation as an educational screening prototype, not a clinically validated diagnostic tool.
<!-- GSD:project-end -->

<!-- GSD:stack-start source:STACK.md -->
## Technology Stack

Technology stack not yet documented. Will populate after codebase mapping or first phase.
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:skills-start source:skills/ -->
## Project Skills

| Skill | Description | Path |
|-------|-------------|------|
| frontend-design | Guidance for distinctive, intentional visual design when building new UI or reshaping an existing one. Helps with aesthetic direction, typography, and making choices that don't read as templated defaults. | `.agents/skills/frontend-design/SKILL.md` |
| systematic-debugging | Use when encountering any bug, test failure, or unexpected behavior, before proposing fixes | `.agents/skills/systematic-debugging/SKILL.md` |
| test-driven-development | Use when implementing any feature or bugfix, before writing implementation code | `.agents/skills/test-driven-development/SKILL.md` |
<!-- GSD:skills-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd-debug` for investigation and bug fixing
- `/gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
