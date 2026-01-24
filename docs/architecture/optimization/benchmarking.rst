Benchmarking
============

Methodology for performance measurement and comparison.

Benchmark Suite
---------------

Standard benchmarks for disTensor performance:

.. code-block:: bash

   # Run full benchmark suite
   make benchmark

   # Run specific benchmark
   make benchmark-throughput
   make benchmark-communication
   make benchmark-memory

Throughput Benchmarks
---------------------

Measure training throughput:

.. code-block:: python

   from distensor.benchmarks import ThroughputBenchmark

   bench = ThroughputBenchmark(
       model_config="llama-7b",
       parallel_config=ParallelConfig(dp=4, tp=2, pp=2),
       batch_size=256,
       sequence_length=2048,
   )

   result = bench.run(warmup_steps=10, measure_steps=100)

   print(f"Throughput: {result.samples_per_second:.1f} samples/sec")
   print(f"Tokens/sec: {result.tokens_per_second:.0f}")
   print(f"TFLOPS: {result.tflops:.1f}")

Communication Benchmarks
------------------------

Measure sync overhead:

.. code-block:: python

   from distensor.benchmarks import CommunicationBenchmark

   bench = CommunicationBenchmark(
       group_size=8,
       tensor_sizes=[1_000_000, 10_000_000, 100_000_000],
   )

   result = bench.run()

   for size, stats in result.allreduce_stats.items():
       print(f"AllReduce {size/1e6:.0f}MB: {stats.avg_ms:.2f}ms")

Memory Benchmarks
-----------------

Measure memory usage:

.. code-block:: python

   from distensor.benchmarks import MemoryBenchmark

   bench = MemoryBenchmark(
       model_config="llama-7b",
       parallel_config=config,
       batch_sizes=[8, 16, 32, 64],
   )

   result = bench.run()

   for bs, mem in result.memory_by_batch_size.items():
       print(f"Batch {bs}: {mem.peak_gb:.2f}GB peak")

Scaling Benchmarks
------------------

Measure scaling efficiency:

.. code-block:: python

   from distensor.benchmarks import ScalingBenchmark

   bench = ScalingBenchmark(
       model_config="llama-7b",
       dp_degrees=[1, 2, 4, 8, 16],
   )

   result = bench.run()

   for dp, throughput in result.throughput_by_dp.items():
       efficiency = throughput / (result.throughput_by_dp[1] * dp)
       print(f"DP={dp}: {throughput:.1f} samples/sec ({efficiency:.1%} efficiency)")

Comparison Benchmarks
---------------------

Compare configurations:

.. code-block:: python

   from distensor.benchmarks import compare_configs

   configs = [
       ParallelConfig(dp=8, tp=1, pp=1),
       ParallelConfig(dp=4, tp=2, pp=1),
       ParallelConfig(dp=2, tp=2, pp=2),
   ]

   results = compare_configs(
       model_config="llama-7b",
       configs=configs,
       metric="throughput",
   )

   for config, result in results.items():
       print(f"{config}: {result.samples_per_second:.1f} samples/sec")

Baseline Comparisons
--------------------

Compare against baseline frameworks:

.. list-table::
   :header-rows: 1

   * - Model
     - Config
     - disTensor
     - FSDP
     - Megatron
   * - LLaMA-7B
     - 8×A100
     - X samples/sec
     - Y samples/sec
     - Z samples/sec
   * - LLaMA-13B
     - 16×A100
     - X samples/sec
     - Y samples/sec
     - Z samples/sec

Reporting
---------

Generate benchmark reports:

.. code-block:: python

   from distensor.benchmarks import generate_report

   report = generate_report(
       results=[throughput_result, comm_result, memory_result],
       output_format="html",
   )

   report.save("benchmark_report.html")

CI Integration
--------------

Run benchmarks in CI:

.. code-block:: yaml

   # .github/workflows/benchmark.yml
   - name: Run benchmarks
     run: make benchmark-ci

   - name: Compare with baseline
     run: python scripts/compare_benchmarks.py

Best Practices
--------------

1. **Warmup**: Always include warmup steps (10-20)
2. **Multiple runs**: Average over 3+ runs for stability
3. **Isolate**: Run on dedicated hardware when possible
4. **Profile**: Use ``torch.profiler`` for detailed analysis
5. **Document**: Record hardware specs, software versions

See Also
--------

- :doc:`opportunities` - Optimization targets
- :doc:`/runbooks/advanced/profiling` - Runtime profiling
