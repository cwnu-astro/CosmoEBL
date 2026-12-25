---
name: Bug report
about: Something the code does that it should not
labels: bug
---

**What happened, and what you expected instead**

**Minimal way to reproduce**

```python
# the smallest script or command that shows it
```

**Provenance**

Every run writes a `*_provenance.json`; paste it, or at least:

- cosmoebl version / git commit (`cosmoebl --version`, and `git_commit` in provenance)
- Python, numpy, scipy, agnpy, astropy, emcee versions (all in provenance)
- OS

**If a number is wrong, what did you compare it against?**

A published table, `legacy/`, an independent calculation. State the tolerance
you expected and the difference you saw.
