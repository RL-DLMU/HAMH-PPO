# Publishing this package to GitHub

This directory is a Git repository with a local `main` branch and an initial
commit. No remote or credentials were configured during preparation.

If you have an existing empty GitHub repository:

```bash
cd HAMH-PPO-clean
git remote add origin git@github.com:<your-org>/<hamh-ppo>.git
git push -u origin main
```

If you do not have a repository yet, create an empty repository on GitHub first
(do not initialize it with a README) and use the same commands.

Do not add the 254 GB `data/` directory to Git. If you need to share the raw
CityFlow data, use a separate data release (Zenodo, institutional storage or a
GitHub release asset) and link it from the README data section.
