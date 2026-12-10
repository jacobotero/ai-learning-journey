# Git Workflow

**Phase 0.0-0.3** · Related: [[Testing with pytest]] · PRs: #1 (autograd engine), #2 (test coverage rescue), #3 (neural network library)

## The one-sentence version
Do each piece of work on a **branch**, commit in small working steps, push it, open a **pull request**, get it reviewed, then **merge** into `master`, so `master` always works.

## The loop I used for 0.2
```powershell
git switch -c autograd-engine          # 1. new branch (-c = create it)
# ... work ...
git add phase0/autograd/engine.py      # 2. stage specific files
git commit -m "Add backward() with topological sort"   # 3. snapshot
git push -u origin autograd-engine     # 4. first push: create branch on GitHub + link it (-u)
git push                               #    later pushes
# 5. open PR on GitHub → review → fix → push (PR updates itself) → merge
git switch master                      # 6. back to main line
git pull                               # 7. download the merge
git branch -d autograd-engine          # 8. delete finished branch
```

## Concepts
- **Branch:** a parallel line of history. `master` stays working; experiments live on branches.
- **Staging (`git add`) vs. committing:** staging picks *what* goes in; committing snapshots it with a message.
- **Pull request:** a page showing the branch's full diff, where reviewers comment line by line before merging. At most companies, no code reaches `master` without one.
- **Merge commit vs. squash:** a merge commit keeps every small commit in history (what I used); squash combines the branch into one commit.
- **`git pull`** is the opposite of `git push`: brings GitHub's changes down.

## Commit messages
- Present tense, as an instruction: **"Add X"**, not "Added X"
- Say what actually changed, accurately (my "alternate constructors" message was wrong: `__radd__` isn't a constructor)

## Fixing mistakes
| Situation | Command | Notes |
|---|---|---|
| Reword the last commit | `git commit --amend -m "..."` | **Only if not pushed yet** |
| Already pushed, then amended (histories diverged; push rejected) | `git push --force-with-lease` | Overwrites GitHub's history. Safe on *my own* branch; dangerous on shared ones. `--with-lease` refuses if someone else pushed |
| Lost a commit (deleted branch) | `git reflog` → find hash → `git cherry-pick <hash>` | reflog = private log of every commit HEAD has been on; kept ~30 days |
| Copy one commit onto another branch | `git cherry-pick <hash>` | |

## Lessons I learned the hard way
1. **Amending a pushed commit** made my laptop and GitHub disagree, so the push was rejected. (Claude wrongly said it wasn't pushed; check with `git status` / `git log origin/<branch>` before amending.)
2. **Merged PR #1 before pushing my last commit.** GitHub merges only what's been pushed. Then the local branch was deleted, so the commit was "lost." Rescued with reflog + cherry-pick into PR #2. **Before merging: check the PR page shows your latest commit.**

3. **Ran `git add notes` from the wrong folder** (`phase0/autograd`). Paths are relative to where you are, so the add failed, the commit had nothing to commit, and only the push ran (pasted commands keep going after a failure). **Check your prompt / `pwd` before git commands; read each command's output.**

## Useful commands from 0.3 (PR #3)
| Command | What it does |
|---|---|
| `git diff <file>` | Show exactly what changed in a file. **Always check before committing or discarding a surprise change** |
| `git restore <file>` | Throw away uncommitted changes to a file (used for VS Code's notebook metadata noise: `"display_name"` changed, nothing real) |
| `git branch -d <branch>` | Delete a local branch, **safely** (refuses if unmerged). `-D` forces it, so avoid it |
| `cd "C:\path with spaces"` | Quotes are needed when a path has spaces |

Deleting a branch on GitHub after merging removes only the **remote** copy; the local one stays until `git branch -d`.

## Other
- `.gitattributes` with `* text=auto eol=lf` fixes Windows CRLF line-ending warnings
- `.gitignore`: venv, `.env`, data, checkpoints, `*.stackdump` (Git Bash crash logs)

## In my own words
<!-- one sentence, written by me -->
