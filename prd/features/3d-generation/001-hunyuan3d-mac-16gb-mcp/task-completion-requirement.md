# Task Completion Requirements

These generic requirements apply to ALL tasks. Each task must satisfy these before being marked complete.

## Verification Steps

1. **Syntax check**: All modified Python files pass `python -m py_compile <file>`
2. **No hardcoded CUDA**: `grep -r "device='cuda'"` on modified files returns zero matches (use device resolver)
3. **No broken imports**: `python -c "import hy3dgen"` succeeds
4. **Git clean**: All changes are committed with descriptive messages
5. **No secrets**: No API keys, tokens, or credentials in committed code

## Expected Outputs

- Syntax check: exit code 0 for each file
- Import check: no ImportError or ModuleNotFoundError
- Git status: no untracked modified files in `hy3dgen/` or project root

## Rollback Procedure

1. `git log --oneline -5` to identify the commit before changes
2. `git revert <commit>` for each task commit (preserves history)
3. Verify `python -c "import hy3dgen"` still works after revert
