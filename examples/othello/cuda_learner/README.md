# A C++/CUDA learner for one Othello network

A prototype beside `core/distributed/learner.py`, to measure what leaving JAX would gain. It
trains `resnet:4x64,block=convnext,layout=pre,expand=2,dw_taps=rays,heads=pooled` and nothing
else, from the same shards and for the same actors (`core/distributed/CONTRACT.md`).

    ./install.sh                                  # its JAX wheels bring nvcc and cuBLAS
    cd examples/othello/cuda_learner && ./build.sh
    build/tests testdata                          # against JAX's saved answers, about a second
    build/learner --run-id dev --weights-root DIR --shards-root DIR

- `layout.h`, `params.cpp`: the network's shapes and where each weight is
- `train.cu`: the training step; `export.cu`: the quantized weights actors load
- `learner.cpp`: the loop; `host.cpp`, `io.cpp`: its arithmetic and files
- `reference.py`: writes `testdata/` from JAX; `native_adapter.py`: JAX's export of this network
- `compare.py`: runs either learner with a real actor, or times both; `bench.cpp`: times steps

Not here: every other network, loss and optimizer setting, validation, metrics for a monitor,
Modal, live overrides, branching from another run, pausing actors, and early or timed publishing.
