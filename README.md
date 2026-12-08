# patches

**What you get:** changes to open-source projects you build yourself (faster, or working where the project's own
release does not), kept as plain `git` patch files that you apply to the project's newest code.

Each project has a folder named after its repository on GitHub (`owner/project`). Each folder has its own `apply.sh`,
its list of patches, the upstream commit they were last tested on (`BASE`), and a page that says what every patch does
for you, how it was measured, and how to apply it.

| Project | What you get | Folder |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Up to 25 % faster generation for i-quant models on Vulkan, faster prompts when one model is split across two or more cards, a slower second card that speeds up generation without slowing prompts | [ggml-org/llama.cpp](ggml-org/llama.cpp) [![check](https://github.com/Cinderella-Man/patches/actions/workflows/llama.cpp.yml/badge.svg)](https://github.com/Cinderella-Man/patches/actions/workflows/llama.cpp.yml) |

A check per project runs against that project's newest code; its badge is green when every patch still applies (and,
where the folder says so, builds and passes the project's own tests).

Cloned this when it was `llama.cpp-patches`? `git pull` still works, and the old `./apply.sh` forwards to
`ggml-org/llama.cpp/apply.sh`.

## License

Each folder's patches are under the license of the project they change (llama.cpp: MIT). The repository's own scripts
and pages are MIT ([LICENSE](LICENSE)).
