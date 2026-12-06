"""RNN_generation

Integrated as an importable package for the Energetic Agent project.

Upstream code was originally written to run as scripts from inside this folder
(e.g. `import configs as cfg`). During integration, we keep the original logic
but switch to package-relative imports so callers can do:

    from RNN_generation.launcher_of_clm import generate

without needing to manipulate `sys.path`.
"""
