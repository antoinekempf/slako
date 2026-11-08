<!-- One topic per pull request. See CONTRIBUTING.md. -->

**What and why**

**Checklist**
- [ ] Every commit has a `Signed-off-by:` line (`git commit -s`)
- [ ] `ctest --test-dir build` passes
- [ ] Formatted with clang-format 22.1.8 (`cmake --build build --target slako-format`), in its own commit if it touches code you did not change
- [ ] A new kernel, matrix source or axis value has a test
- [ ] The change does not move work out of the timed region that an application would pay for, disable verification, or compute a derived metric anywhere but `DerivedMetrics`
- [ ] Docs updated (`README.md`, `docs/`), and `CHANGELOG.md` for anything a user would notice
