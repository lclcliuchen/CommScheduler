# Contributing

Use Python 3.11 or later and run the CPU test suite from the checkout.

```sh
python -m unittest discover -s tests -v
```

For a planner change, include a compact topology and collective fixture that
exercises the behavior through planning and verification. Check the resulting
data placement in the simulator. Use deterministic inputs so the same fixture
can run in CI without GPU hardware.

For a CLI or format change, update the command example or format description
in the [README](README.md). Discuss changes to the topology or schedule schema
alongside the behavior of existing files.

The original MSCCL Tools project and its contribution process are maintained
by [Microsoft and its contributors](https://github.com/microsoft/msccl-tools).
