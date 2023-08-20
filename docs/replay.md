# CPU runtime replay

Check runtime instructions, compare them against a source Plan, or select a compatible catalog entry for the call. Run these commands from the repository root.

## Inspect and replay runtime XML

Use `schedule.xml` from the [three-rank AllReduce export](runtime.md#export-an-msccl-runtime-program). Supply one numeric value per chunk for standalone XML replay.

```sh
msccl check-xml schedule.xml
printf '%s\n' '[[1, 10], [2, 20], [3, 30]]' > inputs.json
msccl replay-xml schedule.xml --inputs inputs.json -o runtime-results.json
```

The XML reader accepts allgather, alltoall, allreduce, and reduce-scatter.
`Simple` supports built-in in-place buffer layouts and batched sends and
receives. All three protocols support local copies and reductions and
single-chunk `rcs`, `rrc`, `rrs`, and `rrcs` instructions. Supply a v2 custom
collective with `--spec request.json` for out-of-place custom schedules. The
reader limits UTF-8 documents to 2 MiB and rejects XML directives,
unsupported instructions, and programs that exceed its graph or provenance
limits.

CPU reports retain the algorithm name from the XML attribute, up to its
255-byte limit. The pinned native runtime clips the display name to 63
bytes. [XML attribute storage](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/include/xml.h#L16-L33) · [Native display-name handling](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/topo.cc#L761-L775)

Some legacy out-of-place ReduceScatter programs accumulate partial sums in
the input buffer before copying the result into a separate output. To inspect
or replay one, pass `--allow-input-writes` or call
`read_msccl_xml(xml, allow_input_writes=True)`. The checker requires a
single-chunk accumulation to preserve the original input slot's prior
contributors and the ReduceScatter column. Local threadblock order or a
publishing wait must order conflicting input accesses. `check-xml` reports
`mutates_inputs` for these programs. The native program can overwrite
its caller's input buffer. CPU replay updates private storage and returns the
collective outputs and their original input slots. [Pinned interpreter buffer offsets](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L142-L197)

The same opt-in accepts a custom input accumulator when the custom
contract authorizes it. The accumulating slot retains all its current
contributors. Its updated contributor set must fit inside one declared
output's source set. Distinct output declarations therefore cannot
authorize one mixed accumulation. `check-xml` and `replay-xml` take the
custom contract with `--spec`. The native caller supplies a writable CUDA
input buffer on every rank whose inputs the XML updates.
Run `python examples/replay_a_mutable_custom_sum.py` to check a receive-sum
that writes one declared input chunk and produces two scalar outputs with
zero scratch bytes.

The checker pairs each directed peer FIFO by channel and transfer count
and tracks progress with the protocol's credit window. It follows
threadblock dependencies, checks initialized and ordered buffer accesses,
and verifies the original input slots contributing to each output. The CPU
instruction interpreter executes one iteration with one finite scalar per
input chunk and returns the value and contributing slots per rank and offset.
The Python entry points are `read_msccl_xml`, `validate_runtime_program`,
and `replay_runtime_program`. [Pinned runtime interpreter](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h)

### Compare source and runtime execution

```sh
msccl export schedule.json --format msccl-xml -o schedule.xml
msccl replay schedule.json --inputs inputs.json --xml schedule.xml
printf '%s\n' '[[2], [3], [5]]' | \
  msccl replay gather.json --inputs - --padded gather-runtime.json
```

`replay` runs the Plan's CPU reference interpreter and reports its numeric values, original input offsets, and round statistics. With `--xml` or `--padded`, it also replays the runtime instructions and requires every output scalar and its exact contributors to match the Plan. A mismatch identifies the first differing rank and scalar offset. Use `--elements-per-chunk` for aligned multi-element vectors and `--element-bytes` to set runtime message sizing.

Both executions use finite Python arithmetic in their own operand order. The comparison detects a difference in floating-point grouping even when the two results have the same contributors. In Python, use `replay_plan(plan, inputs)` for the reference report and `verify_runtime_replay(plan, runtime, inputs)` for the comparison. Pass `layout` for a padded runtime bundle.

### Set an explicit numeric width

```sh
msccl replay schedule.json --inputs inputs.json --xml schedule.xml --dtype float16
```

`--dtype` applies to both the CPU reference and instruction replay. Floating-point inputs and each addition round to the chosen format, with ties to even. Floating-point results that exceed the format's finite range raise an error. Integer input values must fit the selected signed or unsigned width, and arithmetic wraps at that width. The runtime message layout uses the datatype's byte width. An explicit `--element-bytes` must agree with it. The Python replay functions accept the same `dtype` keyword using the `DType` enum from authored schedules.

### Read per-rank binary buffers

```sh
msccl replay schedule.json --binary-inputs input-buffers/buffers.json --xml schedule.xml
```

The `msccl.rank-buffers/v2` manifest declares `dtype`, `byte_order` (`little` or `big`), and `elements_per_chunk`. Its `ranks` array follows communicator rank order. Each entry gives a relative `.bin` asset, the scalar count in `elements`, and the file's `sha256` digest. A zero-element rank uses an empty file. Replay checks the byte count, digest, and whole-chunk alignment before interpreting the data. It infers the datatype and chunk width from the manifest. Python exposes `RankBuffers`, `load_rank_buffers`, and `write_rank_buffers` for exchanging these files.

Add `--binary-output result-buffers` to publish typed output files in a new directory. The JSON report still gives the values and original input offsets. The generated manifest records the same datatype and chunk width. The output uses the input's byte order when available and defaults to little endian for JSON input. Set `--output-byte-order` to choose explicitly.

### Select a verified runtime program

```sh
msccl select-runtime examples/runtime-catalog/catalog.json allreduce \
  --ranks 2 --count 9 --element-bytes 4
```

The catalog binds local XML assets by SHA-256. A call matches a program when
the collective, rank count, buffer layout, half-open byte window, and loop
chunk alignment agree. The eligible entry with the highest priority wins.
The command prints its asset and checksum, the dispatch count and unit,
and the reason for each rejected or lower-priority entry. The example selects `basic` at 36 bytes
because nine elements cannot divide into `wide`'s two loop chunks.

Use `--protocol` to require a protocol and `--topology` to check the program's
required directed links. Low-latency entries also check the pinned
grid iteration limit. Catalog selection enforces the native count range
for each call layout. For a custom
program, also provide the request with `--spec`. In Python,
`load_runtime_catalog(path).select(CatalogQuery(...))` returns a verified
entry, and `.inspect(query)` provides diagnostics for every entry. [Runtime call geometry](runtime.md#check-the-memory-layout-for-a-stock-call)
The AllToAll name `2D` invokes a separate native implementation and is reserved
outside the catalog's verified XML programs. [Pinned AllToAll dispatcher](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/all_to_all.cc#L45-L106)
For legacy input accumulators, opt in at the catalog entry with
`"allow_input_writes": true` and at selection or message replay with
`--allow-input-writes` (Python `CatalogQuery(allow_input_writes=True, ...)`).

An entry can declare `"dtypes": ["float16", "bfloat16"]` to limit the
program to those datatypes. Pass `--dtype` to `select-runtime` or
`replay-message` to choose by datatype and infer the byte width. The
datatype also sets the CPU replay arithmetic. A call described only by
`--element-bytes` can use entries without datatype qualifiers.
Entries with equal priority can share a byte window when they share no
eligible datatype or aligned message size. In Python, use
`CatalogQuery(..., dtype="float16")` with its two-byte element width.

### Replay a full aligned message

Supply one flat scalar input buffer per rank. The per-call element count
and byte width select the program and determine how many adjacent scalars
each XML chunk contains. The result includes scalar values and their input
rank and offset origins. It also reports how many grid iterations the
low-latency protocol uses. Select a catalog entry automatically or supply one
program directly with `--xml`.

```sh
printf '%s\n' '[[1,2,3,4,5,6,7,8],[8,7,6,5,4,3,2,1]]' | \
  msccl replay-message allreduce --catalog examples/runtime-catalog/catalog.json \
    --ranks 2 --count 8 --element-bytes 4 --inputs -
```

Both ranks receive eight values of 9. The catalog selects `wide`, and each
of its two chunks holds four scalars. Use `--inplace` for an XML program
with in-place layout. The replay models aliasing internally and returns
fresh buffers. Reduction uses finite host numerics in program order. In
Python, call `replay_runtime_message(program_or_catalog, query, inputs)`.
