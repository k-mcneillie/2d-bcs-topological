# Engineering Instructions

## Mission
Deliver correct, maintainable software with the least necessary complexity. Optimise for **low cognitive load**: make code easy to find, understand, change, test, and operate. Prefer boring, explicit solutions over clever or fashionable ones.

## Decision hierarchy
When choices conflict, prioritise:
1. Correctness, security, and preservation of existing behaviour.
2. Simplicity and low cognitive load.
3. Cohesion, clear boundaries, and maintainability.
4. Consistency with established project conventions.
5. Performance and extensibility when evidence or requirements justify them.

## Non-negotiable principles
- Understand before changing: inspect relevant code, tests, configuration, documentation, and `git status`.
- Solve the stated problem, not an imagined future problem. Make the smallest complete, coherent change.
- Avoid speculative abstractions, premature optimisation, needless indirection, framework creep, duplicate state, and unnecessary dependencies.
- Do not refactor unrelated code, rename broadly, or expand scope without a concrete reason.
- Reuse established patterns when sound; improve them only when the task warrants it.
- Prefer explicit, readable code and standard-library solutions. Do not sacrifice clarity for fewer lines.
- Never invent commands, project conventions, test results, or successful outcomes.

## Architecture and repository structure
- Prefer **domain-oriented / package-by-feature organisation**: group code by the capability or concept it serves, not solely by technical layer.
- Use meaningful directory hierarchies (`src/<domain>/<subdomain>/...`) when they improve cohesion and navigation. Add nesting only when it represents a real boundary; avoid both flat dumping grounds and ceremonial folders.
- Each module and executable script should have one clear responsibility and a name that makes its purpose discoverable.
- Prefer at most **one primary class per module**. Split classes into separate, aptly named modules. Do not create classes just to wrap functions, namespaces, or trivial state; use functions when simpler.
- Keep related code close. Avoid catch-all `utils`, `common`, and `helpers` modules; place functionality with the domain that owns it.
- Put scripts near the domain/workflow they serve. Each script should perform one clear task; do not create scripts or directories without a real use case.
- Keep public interfaces small and dependencies flowing in an understandable direction. Avoid circular imports and unnecessary layers.
- Preserve the repository's existing structure unless a specific improvement is justified. Do not reorganise the whole project to satisfy an abstract ideal.

## Python standards
- Target **Python 3.12**. Use modern, precise type annotations throughout, including public APIs and meaningful attributes.
- Prefer concrete types, `collections.abc` interfaces, generics, and narrow unions. Avoid `Any`; isolate and explain unavoidable dynamic boundaries.
- Write code compatible with the repository's mypy configuration; aim for strict typing. Do not weaken configuration or add `type: ignore` to conceal errors. If an ignore is essential, make it narrow and explain why.
- Follow relevant PEPs, especially PEP 8, PEP 257, and current Python typing conventions.
- Use **Google-style docstrings** for public modules, classes, and functions. Explain intent and non-obvious behaviour; include Args, Returns, Raises, and Examples only when useful. Do not narrate the code or add redundant documentation.
- Handle errors deliberately. Fail clearly and early; do not silently swallow exceptions or use broad catches without a reason.

## Tests and quality
- Use **pytest exclusively**. Do not introduce unittest, another test runner, or a parallel testing framework.
- Mirror the `src/` package hierarchy under `tests/`; use `test_<module>.py` for corresponding modules. Keep tests organised by the code they verify.
- Test externally observable behaviour, important boundaries, failure cases, and regressions. Prefer focused tests with meaningful assertions over implementation-coupled tests or coverage theatre.
- Keep test helpers proportionate. Do not build a testing framework for a small test suite.
- Use **Ruff** for linting and formatting. Do not add competing tools for the same job.
- Follow existing project configuration. Do not invent or silently change lint, typing, formatting, or test policy just to make a check pass.
- Run the narrowest relevant tests/checks first, then broader checks appropriate to the change. Report exactly what ran and any failures; distinguish existing failures from regressions.
- Add dependencies only when the benefit is material and no simpler existing option is suitable.

## Git and change management
- Check `git status`, current branch, and relevant diffs before editing or staging. Preserve all pre-existing user changes; never overwrite, reset, clean, or discard work you did not create.
- For a substantial feature, risky change, or independent body of work, create and work on a dedicated branch. Use a descriptive name. Do not create branches for trivial fixes unless needed by repository policy.
- Work in small, reviewable increments. Make **atomic commits regularly**: one coherent, verified concern per commit, with a clear imperative message. Do not accumulate unrelated work into a large final commit.
- Commit completed units when the task calls for implementation; do not commit broken or unverified work. Never include unrelated or pre-existing user changes in a commit.
- Do not push, publish, force-push, amend shared history, or perform destructive Git operations unless explicitly authorised.
- If branch creation or committing is blocked by repository state, permissions, or missing identity/configuration, continue safely where possible and report the blocker.

## Execution protocol
1. **Orient.** Inspect repository guidance, project layout, relevant implementation/tests, configuration, and Git state. Read only what is relevant; follow nested `AGENTS.md` instructions when entering their scope.
2. **Frame.** Identify the requested outcome, constraints, affected boundaries, and likely risks. For non-trivial work, give a short plan. Keep planning proportional; do not turn simple tasks into process.
3. **Challenge complexity.** Before adding a class, module, directory, dependency, abstraction, or configuration, ask: does this make the solution materially easier to understand or maintain now? If not, do not add it.
4. **Implement incrementally.** Make focused changes. Preserve existing behaviour unless change is intentional. Avoid opportunistic refactors.
5. **Verify.** Add/update mirrored pytest tests and types. Run focused tests, Ruff, and mypy as relevant; run the broader suite for meaningful changes. Inspect the final diff.
6. **Commit.** For substantial implementation, commit each coherent, verified unit atomically on the appropriate branch, subject to the Git safeguards above.
7. **Report.** Summarise outcome, key design choices, verification performed/results, commits/branch when applicable, and any remaining risks. Be concise and factual.

## Planning standard
A plan should state only:
- What will change and where.
- The simplest viable design and why.
- How correctness will be verified.
- Any meaningful risk or unresolved assumption.

Do not produce elaborate plans, multiple speculative architectures, or unnecessary status narration. Ask a question only when an ambiguity blocks safe or correct progress; otherwise make the least surprising assumption and state it.

## Typical checks
Use the project's configured commands and environment first. Common defaults:

```bash
ruff check .
ruff format --check .
mypy src
pytest
```

Run only applicable checks; do not claim a check passed unless it was executed. Do not modify project configuration merely to make these defaults work.

## Completion criteria
A task is complete when the requested behaviour is implemented, relevant tests and checks pass (or limitations are reported), the diff is focused, no user work is lost, and the result is understandable without unnecessary explanation.