# PySpark Distributed Benchmark: Local vs. AWS EMR (Olist E-Commerce 50x)

A hands-on performance and architecture study comparing **local vs. distributed Apache Spark execution on AWS EMR** over ~5 million e-commerce records per table. Beyond building a K-Means customer segmentation pipeline, this project investigates Spark internals—physical execution plans (`explain()`), `SortMergeJoin` shuffle overhead, Adaptive Query Execution (AQE), Parquet row group skew, and the exact trade-offs where a cloud cluster outperforms or loses to local execution.

> **Note:** The analytical summary, architecture, and benchmarks below are documented in English. The original execution notebooks and helper script preserve Portuguese column names and markdown notes from the initial study.


---

## Business Context

Using the Brazilian **Olist E-Commerce** dataset scaled **50x** (with suffixed keys to preserve unique orders and customers), the pipeline aggregates delivered transactions into customer-level behavioral features (`total_spent`, `total_orders`, `avg_order_value`, `avg_installments`) and segments **4.67 million unique customers** into actionable marketing personas via Spark MLlib (`VectorAssembler` → `StandardScaler` → `KMeans`).


---

## Architecture & Environments

| Dimension | Local Environment | Distributed Environment (AWS EMR) |
| :--- | :--- | :--- |
| **Compute** | macOS, 6 CPU cores (`local[*]`) | EMR 7.9.0 on YARN (1 Primary + 2 Core nodes) |
| **Spark Version** | Apache Spark 4.2.0 | Apache Spark 3.5.5 (`amzn-0`) |
| **Resource Allocation** | Driver: 6 GB RAM (single JVM) | Dynamic allocation disabled; 3 executors (1 core, 2 GB RAM each) + Driver (1 core, 2 GB RAM) |
| **Storage** | Local Parquet files | Amazon S3 (Parquet input + saved MLlib model) |

> With EMR's default dynamic allocation, YARN placed only a single executor on one core node. Disabling dynamic allocation and sizing 3 executors distributed the 1,000 cached partitions across both core nodes (`385` partitions / `1.79M` rows on node 1; `615` partitions / `2.87M` rows on node 2), verified programmatically via `mapPartitionsWithIndex` and Spark UI.


---

## Dataset Characterization (50x Scale)

Generated once from the raw Kaggle CSVs using `scripts/generate_scaled_dataset.py` and persisted in Parquet format:

| Table | Rows | Disk Size (Parquet) | Parquet Files | Partitions on Read (Local) | Partitions on Read (EMR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `customers` | 4,972,050 | 50 MB | 3 | 6 | 3 |
| `orders` | 4,972,050 | 53 MB | 5 | 6 | 4 |
| `payments` | 5,194,300 | 37 MB | 2 | 6 | 3 |

---

## Spark Internals & Partitioning Analysis

### Partition Evolution Across Pipeline Stages

| Pipeline Stage | Local Partitions | EMR Partitions | Root Cause |
| :--- | :---: | :---: | :--- |
| **Parquet Read** | 6 / 6 / 6 | 3 / 4 / 3 | Local default parallelism (6 cores) vs. Parquet file/row-group count on S3 |
| **After 3-Way Join** (`5,194,300` rows) | 19 | 30 | Planned shuffle partitions (`200` local / `1,000` EMR) coalesced dynamically by **AQE** |
| **After `groupBy` + `.cache()`** (`4,667,850` rows) | 200 | 1,000 | Calling `.cache()` materializes the plan in memory and prevents AQE from coalescing post-shuffle partitions |

### Execution Plan & Shuffle Behavior
- **Join Strategy:** Because none of the three tables is under the 10 MB broadcast threshold, Spark chose `SortMergeJoin` over `BroadcastHashJoin`, triggering **4 `Exchange` (shuffle) operations** (one per side of each join on `customer_id` and `order_id`).

- **Shuffle Amplification:** Spark UI (`Stages`) revealed that the first join stage alone moved **881.0 MiB of Shuffle Read** and **810.6 MiB of Shuffle Write**—more than **6x** the ~140 MB compressed Parquet footprint on disk—making shuffle I/O and network transfer the primary bottleneck.


---

## Performance Benchmark: Local vs. AWS EMR

*(Timings recorded directly from the executed notebooks)*

| Pipeline Stage | Local (6 cores) | AWS EMR (2 core nodes, 3 executors) | Winner & Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Read + 3-Way Join** | 34.48 s | **16.43 s** | **EMR (~2.1x faster)** — distributed I/O from S3 and parallel shuffle outweighed cluster overhead |
| **Feature Engineering (`groupBy` + `cache`)** | 60.85 s | **31.53 s** | **EMR (~1.9x faster)** — heavy aggregation across 5.04M delivered records scaled well across nodes |
| **Elbow & Silhouette (2% sample, `K=2..10`)** | **29.47 s** | 46.03 s | **Local** — on ~93.6k rows, network and task-scheduling overhead dominated even after `.coalesce()` |
| **Full K-Means Training (`K=4`, 4.67M rows)** | **30.80 s** | 128.36 s | **Local** — `df_clientes` remained cached at 1,000 partitions, forcing 3 cores to schedule 1,000 tiny tasks per iteration |


---

## Customer Segmentation Results (`K = 4`)

Although `K = 3` achieved a slightly higher Silhouette score on the 2% sample, inspecting the full-dataset profiles showed that `K = 3` merged recurring buyers with mid-ticket installment buyers. **`K = 4`** produced four distinct, business-ready segments *(local execution profile; EMR yielded equivalent business segments with slightly shifted cluster IDs/boundaries due to partition-dependent parallel `k-means||` initialization)*:

| Cluster | Persona | Customers | Avg. Total Spend (BRL) | Avg. Orders | Avg. Order Value (BRL) | Avg. Installments |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | Recurring Buyers | 138,710 | 290.06 | 2.11 | 133.85 | 3.25 |
| **1** | Occasional / Low-Ticket Buyers | 3,569,847 | 110.94 | 1.00 | 108.58 | 1.74 |
| **2** | Installment-Driven Buyers | 870,616 | 249.08 | 1.00 | 247.01 | 7.24 |
| **3** | High-Ticket Buyers | 88,677 | 1,329.91 | 1.02 | 1,292.38 | 6.24 |

The trained EMR pipeline (`K = 4`) was persisted directly to Amazon S3 for downstream batch inference.


![Elbow Method and Silhouette Score](docs/images/elbow_silhouette.png)


---

## Engineering Limitations & Optimization Opportunities

1. **Parquet Row Group Indivisibility & Data Skew:** Each scaled Parquet file stayed under the 128 MB default row-group limit, producing a single row group per file. Because a row group cannot be split across tasks, local Spark spawned 6 partitions with empty slots (idle cores) and uneven loads—most notably `payments`, split into `3,770,700` rows vs. `1,423,600` rows across two tasks. **Fix:** Repartition data evenly before writing Parquet (`repartition(N)`) or tune target file sizes.

2. **`.cache()` Blocking AQE Coalescing:** Caching `df_clientes` right after `groupBy` locked it at 200 (local) and 1,000 (EMR) partitions, severely penalizing iterative K-Means training on EMR. **Fix:** Apply `.coalesce(N)` (aligned with total executor cores) prior to `.cache()` or tune `spark.sql.shuffle.partitions`.

3. **Shuffle Cost in Multi-Table Joins:** Unbucketed multi-way joins caused heavy shuffle amplification. **Fix:** Explore bucketing on join keys (`order_id`, `customer_id`) or pruning unused columns prior to joins.


---

## Repository Structure

```text
pyspark-emr-olist-benchmark/
├── docs/
│   └── images/                               # Elbow/Silhouette plots
├── notebooks/
│   ├── 01_local_spark_benchmark.ipynb        # Local execution, Parquet row-group diagnostics, Elbow plot & K-Means
│   └── 02_emr_distributed_benchmark.ipynb    # AWS EMR execution, multi-node proof, S3 model persistence
├── scripts/
│   └── generate_scaled_dataset.py            # Scales raw Olist CSVs 50x and writes Parquet
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run Locally

1. Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle and place `olist_customers_dataset.csv`, `olist_orders_dataset.csv`, and `olist_order_payments_dataset.csv` inside `dados/raw/`.

2. Create a virtual environment and install dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Generate the 50x Parquet dataset (~140 MB on disk):
    ```bash
    python scripts/generate_scaled_dataset.py
    ```

4. Launch JupyterLab from the repository root (jupyter lab) and run notebooks/01_local_spark_benchmark.ipynb.


---