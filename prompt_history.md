
## Prompt: setup error without flash-attn
"there is an error with setup: no module named flash_attn_2_cuda, fix it and test with spec-tester"
Outcome: vtx 1.1.0 (vortex, used by evo2) imports flash-attn's CUDA extension flash_attn_2_cuda whenever evo2 is imported, although with use_flash_attn False it never calls it. evo2_model.flash_attn_installed() registers an empty stand-in for it when flash-attn is not installed (or broken), before load_evo2 imports evo2; setup.py's import check imports evo2 the same way. Checked on CPU against the real vtx 1.1.0 and evo2 main: evo2 imports, the 7B config builds with flash-attn off, forward, backward and kv-cache generation never touch the stand-in. Spec test: a broken flash-attn no longer counts as installed on a second load in the same process; a failing evo2_model import in setup's check names itself instead of failing every package. 100 tests pass. Not yet run on a GPU.
"commit my README changes too"
Outcome: committed separately.
