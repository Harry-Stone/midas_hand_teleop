# AGENTS.md

Rules for coding agents (and anyone else) working in this repository.

## Python dependencies

Documentation must never tell anyone to pip-install into the system Python: no
`pip install --user`, no `sudo pip install`, no `--break-system-packages`. Pip-only
dependencies go into the workspace's virtual environment, `.venv` (git-ignored):

```bash
python3 -m venv .venv                     # once, if the workspace has no .venv yet
.venv/bin/python -m pip install <package>
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages:$PYTHONPATH"
```

The nodes are stamped with the system `/usr/bin/python3` by colcon, so activating the venv
is not enough; the `export` (after sourcing ROS) is what lets them find the venv's packages.
Write any new install instructions this way.

If a user asks for a direct system install on their own machine, you may do it for them,
but that route never goes into a README, a notes file, a code comment or any other
documentation in the repository.

## Branches and pull requests

- No direct commits to `main`. Each feature or fix goes on its own branch, named for
  what it does (e.g. `add-bimanual`, `add-encoder-based-controllers`), made from an
  up-to-date `main`.
- When the feature is done, push the branch and open a pull request into `main`.

## Commits

- Keep commits atomic: one logical change per commit, which builds and passes the tests
  on its own. Do not mix unrelated changes, and do not commit files that are not part
  of the change.
- Follow the existing style. The subject is a tag in capitals and a short description in
  the imperative or as a noun phrase, with no full stop:

  ```
  [ADD] Encoder hand controller as a stand-in for the force sensors
  [FIX] Drop a local folder path from the hand README
  [CHANGE] Encoder sensitivity default 0.1 -> 0.07 N/count
  [UPDATE] Hand response eval script
  [DOCS] Install pip dependencies into the workspace venv
  ```

  `[ADD]` new features or files, `[FIX]` bugs, `[CHANGE]` changed behaviour or defaults,
  `[UPDATE]` reworks of something existing, `[DOCS]` documentation only.
- After a blank line, the body says what changed and why, wrapped at about 72 columns.
- No attribution of third party AI services in commits or pull requests unless specifically requested by the user.
